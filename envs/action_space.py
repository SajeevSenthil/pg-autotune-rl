"""PostgreSQL action templates, validation, and execution for the RL environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

try:
    from psycopg import sql
except ImportError:  # pragma: no cover - exercised only without database dependencies
    try:
        from psycopg2 import sql
    except ImportError:
        sql = None  # type: ignore[assignment]

from .types import Action

ACTIONS: list[dict[str, list[str] | str]] = [
    {"type": "create_index", "params": ["table", "column"]},
    {"type": "drop_index", "params": ["index_name"]},
    {"type": "partition_table", "params": ["table", "key_column"]},
    {"type": "set_cache_size", "params": ["delta_mb"]},
    {"type": "toggle_parallel_execution", "params": ["enabled"]},
    {"type": "create_materialized_view", "params": ["name", "query"]},
    {"type": "vacuum", "params": ["table"]},
    {"type": "analyze", "params": ["table"]},
    {"type": "no_op", "params": []},
]

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_INDEX_COLUMNS = re.compile(r"\(([^)]+)\)")


@dataclass(frozen=True)
class ActionResult:
    """Outcome of one action attempt, including failures suitable for a reward penalty."""

    success: bool
    action: Action
    message: str
    execution_time_ms: float
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def action_type(self) -> str:
        return self.action.type


class ActionSpace:
    """Validate and execute the Phase 1 PostgreSQL tuning action schema."""

    VALID_ACTIONS = {str(template["type"]) for template in ACTIONS}

    def __init__(self, existing_indexes_path: str | Path | None = None) -> None:
        self.existing_indexes_path = Path(existing_indexes_path or Path(__file__).resolve().parents[1] / "benchmarks" / "dvdrental" / "existing_indexes.md")
        self._documented_indexes = self._load_documented_indexes()

    def _load_documented_indexes(self) -> set[tuple[str, str]]:
        """Read baseline index columns from the Phase 0 catalog artifact."""
        if not self.existing_indexes_path.is_file():
            raise FileNotFoundError(f"Existing-index catalog not found: {self.existing_indexes_path}")
        indexes: set[tuple[str, str]] = set()
        for line in self.existing_indexes_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("|") or "CREATE" not in line:
                continue
            cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
            if len(cells) < 3:
                continue
            table, definition = cells[0], cells[2]
            match = _INDEX_COLUMNS.search(definition)
            if match:
                indexes.update((table, column.strip().strip('"')) for column in match.group(1).split(","))
        return indexes

    @staticmethod
    def _state_indexes(state: Mapping[str, Any]) -> set[tuple[str, str]]:
        indexes: set[tuple[str, str]] = set()
        for index in state.get("indexes", []):
            table = str(index.get("table", ""))
            match = _INDEX_COLUMNS.search(str(index.get("definition", "")))
            if match:
                indexes.update((table, column.strip().strip('"')) for column in match.group(1).split(","))
        return indexes

    def validate(self, action: Mapping[str, Any], state: Mapping[str, Any] | None = None) -> Action:
        """Return a canonical action or raise for invalid schema/catalog requests."""
        source = dict(action)
        if "index" in source and "index_name" not in source:  # compatibility with pre-Phase-1 callers
            source["index_name"] = source.pop("index")
        candidate = Action.from_mapping(source)
        if candidate.type not in self.VALID_ACTIONS:
            raise ValueError(f"Unsupported action: {candidate.type!r}")
        required = next(template["params"] for template in ACTIONS if template["type"] == candidate.type)
        missing = [str(name) for name in required if candidate.parameters.get(str(name)) in (None, "")]
        if missing:
            raise ValueError(f"{candidate.type} requires: {', '.join(missing)}")
        for name in ("table", "column", "index_name", "key_column", "name"):
            if name in candidate.parameters and not _IDENTIFIER.fullmatch(str(candidate.parameters[name])):
                raise ValueError(f"Invalid PostgreSQL identifier for {name}")
        if candidate.type == "create_index":
            pair = (str(candidate.parameters["table"]), str(candidate.parameters["column"]))
            if pair in self._documented_indexes or (state and pair in self._state_indexes(state)):
                raise ValueError(f"{pair[0]}.{pair[1]} already has an index")
        return candidate

    def get_valid_actions(self, state: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Return concrete, currently valid actions derived from an observation."""
        table_rows = [row for row in state.get("table_statistics", []) if row.get("table")]
        tables = [str(row["table"]) for row in table_rows]
        indexed = self._documented_indexes | self._state_indexes(state)
        candidates: list[dict[str, Any]] = [{"type": "no_op"}]
        for row in table_rows:
            table = str(row["table"])
            if float(row.get("dead_rows", 0) or 0) > 0:
                candidates.append({"type": "vacuum", "table": table})
            # Older callers may not expose this PostgreSQL statistic yet; retain their
            # previous action set while live observations only offer ANALYZE when due.
            modifications = row.get("modifications_since_analyze")
            if modifications is None or float(modifications or 0) > 0:
                candidates.append({"type": "analyze", "table": table})
        candidates.extend({"type": "drop_index", "index_name": str(index["index"])} for index in state.get("indexes", []) if str(index.get("index", "")).startswith("rl_idx_"))
        scan_pressure = {str(row["table"]): float(row.get("sequential_scans", 0) or 0) for row in table_rows}
        ranked_indexes = sorted(
            state.get("index_candidates", []),
            key=lambda item: (-scan_pressure.get(str(item.get("table", "")), 0.0), str(item.get("table", "")), str(item.get("column", ""))),
        )
        for item in ranked_indexes[:12]:
            table, column = str(item.get("table", "")), str(item.get("column", ""))
            if _IDENTIFIER.fullmatch(table) and _IDENTIFIER.fullmatch(column) and (table, column) not in indexed:
                candidates.append({"type": "create_index", "table": table, "column": column})
        return candidates

    def execute_action(self, conn: Any, action: Mapping[str, Any], *, state: Mapping[str, Any] | None = None, hypothetical: bool = False) -> ActionResult:
        """Execute an action; `hypothetical=True` uses HypoPG for create-index actions."""
        started = time.perf_counter()
        candidate = Action.from_mapping(dict(action))
        try:
            candidate = self.validate(action, state)
            details = self._execute(conn, candidate, hypothetical)
            return ActionResult(True, candidate, str(details.pop("message")), (time.perf_counter() - started) * 1000, details)
        except Exception as exc:
            if not getattr(conn, "autocommit", False):
                conn.rollback()
            return ActionResult(False, candidate, str(exc), (time.perf_counter() - started) * 1000)

    execute = execute_action

    def _execute(self, conn: Any, action: Action, hypothetical: bool) -> dict[str, Any]:
        if sql is None:
            raise RuntimeError("Install psycopg[binary] to execute PostgreSQL actions")
        parameters = action.parameters
        if action.type == "no_op":
            return {"message": "No operation"}
        if hypothetical and action.type != "create_index":
            raise ValueError("HypoPG evaluation is supported only for create_index actions")
        if action.type in {"vacuum", "analyze"}:
            conn.commit()
            previous_autocommit = conn.autocommit
            conn.autocommit = True
            try:
                command = "VACUUM ANALYZE" if action.type == "vacuum" else "ANALYZE"
                with conn.cursor() as cursor:
                    cursor.execute(sql.SQL("{} {}").format(sql.SQL(command), sql.Identifier(str(parameters["table"]))))
            finally:
                conn.autocommit = previous_autocommit
            return {"message": f"{action.type} completed"}

        with conn.cursor() as cursor:
            if action.type == "create_index":
                index_name = str(parameters.get("index_name", f"rl_idx_{parameters['table']}_{parameters['column']}"))
                statement = sql.SQL("CREATE INDEX {} ON {} ({})").format(sql.Identifier(index_name), sql.Identifier(str(parameters["table"])), sql.Identifier(str(parameters["column"])))
                if hypothetical:
                    cursor.execute("SELECT indexrelid, indexname FROM hypopg_create_index(%s)", (statement.as_string(conn),))
                    index_id, hypothetical_name = cursor.fetchone()
                    return {"message": "Hypothetical index created", "hypothetical": True, "hypopg_id": int(index_id), "index": hypothetical_name}
                cursor.execute(statement)
            elif action.type == "drop_index":
                cursor.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(str(parameters["index_name"]))))
            elif action.type == "partition_table":
                cursor.execute(sql.SQL("ALTER TABLE {} PARTITION BY RANGE ({})").format(sql.Identifier(str(parameters["table"])), sql.Identifier(str(parameters["key_column"]))))
            elif action.type == "set_cache_size":
                cursor.execute("SELECT pg_size_bytes(setting) / 1048576 FROM pg_settings WHERE name = 'effective_cache_size'")
                current_mb = int(cursor.fetchone()[0])
                target_mb = max(16, current_mb + int(parameters["delta_mb"]))
                cursor.execute(sql.SQL("ALTER SYSTEM SET effective_cache_size = {}").format(sql.Literal(f"{target_mb}MB")))
                cursor.execute("SELECT pg_reload_conf()")
            elif action.type == "toggle_parallel_execution":
                cursor.execute(sql.SQL("ALTER SYSTEM SET max_parallel_workers_per_gather = {}").format(sql.Literal("2" if bool(parameters["enabled"]) else "0")))
                cursor.execute("SELECT pg_reload_conf()")
            elif action.type == "create_materialized_view":
                cursor.execute(sql.SQL("CREATE MATERIALIZED VIEW {} AS ").format(sql.Identifier(str(parameters["name"]))) + sql.SQL(str(parameters["query"])))
        conn.commit()
        return {"message": f"{action.type} completed", "hypothetical": False}
