"""Collect bounded, portable database observations and render them for policies."""
from __future__ import annotations
from collections import deque
from typing import Any, Mapping

class StateBuilder:
    def __init__(self, history_size: int = 10) -> None: self.benchmark_history: deque[dict[str, Any]] = deque(maxlen=history_size)
    def _query(self, conn: Any, query: str) -> list[tuple[Any, ...]]:
        with conn.cursor() as cur: cur.execute(query); return cur.fetchall()
    def get_indexes(self, conn: Any) -> list[dict[str, Any]]:
        return [{"schema": a, "table": b, "index": c, "definition": d} for a,b,c,d in self._query(conn, "SELECT schemaname,tablename,indexname,indexdef FROM pg_indexes WHERE schemaname='public' ORDER BY tablename,indexname")]
    def get_table_statistics(self, conn: Any) -> list[dict[str, Any]]:
        fields=("table","live_rows","dead_rows","sequential_scans","index_scans","inserts","updates","deletes")
        rows=self._query(conn,"SELECT relname,n_live_tup,n_dead_tup,seq_scan,idx_scan,n_tup_ins,n_tup_upd,n_tup_del FROM pg_stat_user_tables ORDER BY relname")
        return [dict(zip(fields,row)) for row in rows]
    def get_query_statistics(self, conn: Any) -> list[dict[str, Any]]:
        try:
            rows=self._query(conn,"SELECT query,calls,total_exec_time,mean_exec_time,rows FROM pg_stat_statements WHERE query NOT ILIKE '%pg_stat_statements%' ORDER BY calls DESC LIMIT 20")
            return [{"query":str(a).strip(),"calls":int(b),"total_execution_time_ms":float(c),"average_execution_time_ms":float(d),"rows_returned":int(e)} for a,b,c,d,e in rows]
        except Exception: conn.rollback(); return []
    def get_cache_statistics(self, conn: Any) -> dict[str, Any]:
        read, hit=self._query(conn,"SELECT COALESCE(SUM(heap_blks_read),0),COALESCE(SUM(heap_blks_hit),0) FROM pg_statio_user_tables")[0]; total=read+hit
        return {"blocks_read":int(read),"blocks_hit":int(hit),"cache_hit_ratio":float(hit/total) if total else 0.0}
    def add_benchmark_result(self, result: Mapping[str, Any]) -> None: self.benchmark_history.append(dict(result))
    def get_recent_benchmarks(self) -> list[dict[str, Any]]: return list(self.benchmark_history)
    def build_state(self, conn: Any) -> dict[str, Any]: return {"indexes":self.get_indexes(conn),"table_statistics":self.get_table_statistics(conn),"query_statistics":self.get_query_statistics(conn),"cache_statistics":self.get_cache_statistics(conn),"recent_benchmarks":self.get_recent_benchmarks()}

def state_to_prompt(state: Mapping[str, Any], max_queries: int = 8) -> str:
    lines=["Database tuning state:", f"- Cache hit ratio: {float(state.get('cache_statistics',{}).get('cache_hit_ratio',0)):.1%}"]
    lines.append("- Tables: "+", ".join(f"{x['table']} ({x.get('live_rows',0)} rows)" for x in state.get("table_statistics",[])[:12]))
    lines.append("- Indexes: "+", ".join(str(x.get("index")) for x in state.get("indexes",[])[:20]))
    queries=state.get("query_statistics",[])[:max_queries]
    if queries: lines.append("- Frequent queries: "+"; ".join(f"{q['calls']} calls: {str(q['query'])[:120]}" for q in queries))
    return "\n".join(lines)

def build_state(conn: Any) -> dict[str, Any]: return StateBuilder().build_state(conn)
