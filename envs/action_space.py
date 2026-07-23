"""Validation and execution of the PostgreSQL tuning action schema."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Mapping

try:
    from psycopg import sql
except ImportError:  # pragma: no cover - supports local psycopg2 installations
    try:
        from psycopg2 import sql
    except ImportError:  # validation remains useful before database extras are installed
        sql = None  # type: ignore[assignment]

from .types import Action

ACTIONS = (
    {"type": "create_index", "params": ("table", "column")},
    {"type": "drop_index", "params": ("index",)},
    {"type": "set_cache_size", "params": ("delta_mb",)},
    {"type": "toggle_parallel_execution", "params": ("enabled",)},
    {"type": "create_materialized_view", "params": ("name", "query")},
    {"type": "vacuum", "params": ("table",)}, {"type": "analyze", "params": ("table",)},
    {"type": "no_op", "params": ()},
)
_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

@dataclass(frozen=True)
class ActionResult:
    success: bool
    action: Action
    message: str
    execution_time_ms: float
    details: Mapping[str, Any] = field(default_factory=dict)
    @property
    def action_type(self) -> str: return self.action.type


class ActionSpace:
    """Safely performs only actions represented by :data:`ACTIONS`."""
    VALID_ACTIONS = {item["type"] for item in ACTIONS}

    def validate(self, action: Mapping[str, Any], state: Mapping[str, Any] | None = None) -> Action:
        candidate = Action.from_mapping(dict(action))
        if candidate.type not in self.VALID_ACTIONS:
            raise ValueError(f"Unsupported action: {candidate.type!r}")
        required = next(item["params"] for item in ACTIONS if item["type"] == candidate.type)
        missing = [key for key in required if candidate.parameters.get(key) in (None, "")]
        if missing: raise ValueError(f"{candidate.type} requires: {', '.join(missing)}")
        for key in ("table", "column", "index", "name"):
            if key in candidate.parameters and not _IDENTIFIER.fullmatch(str(candidate.parameters[key])):
                raise ValueError(f"Invalid PostgreSQL identifier for {key}")
        if candidate.type == "create_index" and state:
            table, column = str(candidate.parameters["table"]), str(candidate.parameters["column"])
            for index in state.get("indexes", []):
                definition = str(index.get("definition", "")).lower()
                if index.get("table") == table and re.search(rf"\(.*\b{re.escape(column)}\b.*\)", definition):
                    raise ValueError(f"{table}.{column} already has an index")
        return candidate

    def get_valid_actions(self, state: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Return concrete low-risk candidates based on catalog state plus no-op."""
        tables = [row["table"] for row in state.get("table_statistics", []) if row.get("table")]
        indexes = state.get("indexes", [])
        candidates: list[dict[str, Any]] = [{"type": "no_op"}, {"type": "analyze"}, {"type": "vacuum"}]
        candidates += [{"type": "analyze", "table": table} for table in tables]
        candidates += [{"type": "vacuum", "table": table} for table in tables]
        candidates += [{"type": "drop_index", "index": item["index"]} for item in indexes
                       if str(item.get("index", "")).startswith("rl_idx_")]
        return candidates

    def execute(self, conn: Any, action: Mapping[str, Any], *, state: Mapping[str, Any] | None = None,
                hypothetical: bool = False) -> ActionResult:
        started = time.perf_counter()
        candidate = Action.from_mapping(dict(action))
        try:
            candidate = self.validate(action, state)
            details = self._execute(conn, candidate, hypothetical)
            return ActionResult(True, candidate, str(details.pop("message")), (time.perf_counter()-started)*1000, details)
        except Exception as exc:
            if not getattr(conn, "autocommit", False): conn.rollback()
            return ActionResult(False, candidate, str(exc), (time.perf_counter()-started)*1000)

    execute_action = execute

    def _execute(self, conn: Any, action: Action, hypothetical: bool) -> dict[str, Any]:
        if sql is None:
            raise RuntimeError("Install psycopg[binary] to execute PostgreSQL actions")
        p = action.parameters
        if action.type == "no_op": return {"message": "No operation"}
        if action.type == "vacuum" or action.type == "analyze":
            conn.commit(); previous = conn.autocommit; conn.autocommit = True
            try:
                statement = action.type.upper() + (" ANALYZE" if action.type == "vacuum" else "")
                with conn.cursor() as cur:
                    cur.execute(sql.SQL("{} {} ").format(sql.SQL(statement), sql.Identifier(str(p["table"]))) if p.get("table") else statement)
            finally: conn.autocommit = previous
            return {"message": f"{action.type} completed"}
        with conn.cursor() as cur:
            if action.type == "create_index":
                statement = sql.SQL("CREATE INDEX {} ON {} ({})").format(
                    sql.Identifier(str(p.get("index_name", f"rl_idx_{p['table']}_{p['column']}"))), sql.Identifier(str(p["table"])), sql.Identifier(str(p["column"])))
                if hypothetical:
                    cur.execute("SELECT * FROM hypopg_create_index(%s)", (statement.as_string(conn),))
                else: cur.execute(statement)
            elif action.type == "drop_index": cur.execute(sql.SQL("DROP INDEX IF EXISTS {} ").format(sql.Identifier(str(p["index"]))))
            elif action.type == "set_cache_size":
                cur.execute("SELECT setting::int FROM pg_settings WHERE name='shared_buffers'"); current = int(cur.fetchone()[0])
                cur.execute(sql.SQL("ALTER SYSTEM SET shared_buffers = {} ").format(sql.Literal(f"{max(16, current + int(p['delta_mb']))}MB"))); cur.execute("SELECT pg_reload_conf()")
            elif action.type == "toggle_parallel_execution": cur.execute("SET max_parallel_workers_per_gather = %s", (2 if p["enabled"] else 0,))
            elif action.type == "create_materialized_view":
                cur.execute(sql.SQL("CREATE MATERIALIZED VIEW {} AS ").format(sql.Identifier(str(p["name"]))) + sql.SQL(str(p["query"])))
        conn.commit()
        return {"message": f"{action.type} completed", "hypothetical": hypothetical}
