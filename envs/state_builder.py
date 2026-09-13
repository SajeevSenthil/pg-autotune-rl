"""Build compact PostgreSQL observations for the Phase 1 RL environment."""

from __future__ import annotations

from collections import deque
import re
from typing import Any, Mapping


class StateBuilder:
    """Collect catalog, workload, cache, and benchmark-history features."""

    def __init__(self, history_size: int = 10) -> None:
        self.benchmark_history: deque[dict[str, Any]] = deque(maxlen=history_size)

    @staticmethod
    def _query(conn: Any, query: str, parameters: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with conn.cursor() as cursor:
            cursor.execute(query, parameters)
            return cursor.fetchall()

    def get_indexes(self, conn: Any) -> list[dict[str, Any]]:
        rows = self._query(conn, """
            SELECT schemaname, tablename, indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'public'
            ORDER BY tablename, indexname
        """)
        return [{"schema": schema, "table": table, "index": name, "definition": definition} for schema, table, name, definition in rows]

    def get_table_statistics(self, conn: Any) -> list[dict[str, Any]]:
        rows = self._query(conn, """
            SELECT relname, n_live_tup, n_dead_tup, seq_scan, idx_scan,
                   n_tup_ins, n_tup_upd, n_tup_del, n_mod_since_analyze
            FROM pg_stat_user_tables
            ORDER BY relname
        """)
        fields = ("table", "live_rows", "dead_rows", "sequential_scans", "index_scans", "inserts", "updates", "deletes", "modifications_since_analyze")
        return [dict(zip(fields, row)) for row in rows]

    def get_query_statistics(self, conn: Any) -> list[dict[str, Any]]:
        try:
            rows = self._query(conn, """
                SELECT query, calls, total_exec_time, mean_exec_time, rows
                FROM pg_stat_statements
                WHERE query NOT ILIKE '%pg_stat_statements%'
                ORDER BY calls DESC
                LIMIT 20
            """)
        except Exception:
            conn.rollback()
            return []
        return [
            {
                "query": str(query).strip(), "calls": int(calls),
                "total_execution_time_ms": float(total), "average_execution_time_ms": float(mean),
                "rows_returned": int(returned_rows),
            }
            for query, calls, total, mean, returned_rows in rows
        ]

    def get_cache_statistics(self, conn: Any) -> dict[str, Any]:
        blocks_read, blocks_hit = self._query(conn, """
            SELECT COALESCE(SUM(heap_blks_read), 0), COALESCE(SUM(heap_blks_hit), 0)
            FROM pg_statio_user_tables
        """)[0]
        total = blocks_read + blocks_hit
        return {
            "blocks_read": int(blocks_read), "blocks_hit": int(blocks_hit),
            "cache_hit_ratio": float(blocks_hit / total) if total else 0.0,
        }

    def get_index_candidates(self, conn: Any) -> list[dict[str, str]]:
        """Return bounded single-column candidates not already in a catalog index.

        These are candidates, not recommendations: the policy still decides whether an
        index is worthwhile from workload/query statistics.
        """
        rows = self._query(conn, """
            SELECT columns.table_name, columns.column_name
            FROM information_schema.columns AS columns
            JOIN pg_stat_user_tables AS tables ON tables.schemaname = columns.table_schema
                                              AND tables.relname = columns.table_name
            WHERE columns.table_schema = 'public'
              AND data_type NOT IN ('bytea', 'json', 'jsonb', 'tsvector')
            ORDER BY table_name, ordinal_position
        """)
        return [{"table": str(table), "column": str(column)} for table, column in rows[:80]]

    def add_benchmark_result(self, result: Mapping[str, Any]) -> None:
        self.benchmark_history.append(dict(result))

    def get_recent_benchmarks(self) -> list[dict[str, Any]]:
        return list(self.benchmark_history)

    def build_state(self, conn: Any) -> dict[str, Any]:
        """Return the complete Phase 1 observation, including recent workload results."""
        return {
            "indexes": self.get_indexes(conn),
            "table_statistics": self.get_table_statistics(conn),
            "query_statistics": self.get_query_statistics(conn),
            "cache_statistics": self.get_cache_statistics(conn),
            "recent_benchmarks": self.get_recent_benchmarks(),
            "index_candidates": self.get_index_candidates(conn),
        }


def state_to_prompt(state: Mapping[str, Any], max_tokens: int = 760) -> str:
    """Serialize an observation as a bounded policy prompt of roughly 500–800 tokens."""
    cache = state.get("cache_statistics", {})
    lines = [
        "PostgreSQL tuning observation. Return only one safe JSON action from the provided candidates.",
        f"Cache: hit ratio {float(cache.get('cache_hit_ratio', 0.0)):.1%}; reads={cache.get('blocks_read', 0)}; hits={cache.get('blocks_hit', 0)}.",
        "Tables: " + "; ".join(
            f"{item.get('table')} rows≈{item.get('live_rows', 0)} dead≈{item.get('dead_rows', 0)} mod={item.get('modifications_since_analyze', 0)} seq={item.get('sequential_scans', 0)} idx={item.get('index_scans', 0)}"
            for item in state.get("table_statistics", [])[:15]
        ),
        "Indexes: " + ", ".join(f"{item.get('table')}.{item.get('index')}" for item in state.get("indexes", [])[:30]),
    ]
    queries = state.get("query_statistics", [])[:10]
    if queries:
        query_summaries = []
        for item in queries:
            compact_sql = re.sub(r"\s+", " ", str(item.get("query", "")))[:180]
            query_summaries.append(f"calls={item.get('calls', 0)} mean_ms={float(item.get('average_execution_time_ms', 0)):.2f} sql={compact_sql}")
        lines.append("Frequent queries: " + " | ".join(query_summaries))
    history = state.get("recent_benchmarks", [])[-5:]
    if history:
        lines.append("Recent benchmarks: " + "; ".join(
            f"tps={item.get('tps', 0)} avg_ms={item.get('latency_avg', item.get('avg_latency_ms', 0))} p95_ms={item.get('latency_p95', item.get('p95_latency_ms', 0))}"
            for item in history
        ))
    prompt = "\n".join(lines)
    # Whitespace-delimited token approximation avoids a tokenizer dependency.
    words = prompt.split()
    return " ".join(words[:max_tokens])


def build_state(conn: Any) -> dict[str, Any]:
    """Convenience function for one-off state collection."""
    return StateBuilder().build_state(conn)
