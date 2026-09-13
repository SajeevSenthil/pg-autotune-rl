"""Gymnasium environment that executes real PostgreSQL tuning transitions."""
from __future__ import annotations
from typing import Any, Mapping
try:
    import gymnasium as gym
except ImportError:  # allows reward/action utilities to be imported before extras are installed
    class _Env:  # pragma: no cover - exercised only in minimal installations
        def reset(self, *, seed: int | None = None): self.np_random = None
    class _Gym: Env = _Env
    gym = _Gym()
try: import psycopg
except ImportError: psycopg = None

from benchmarks.dvdrental.workload.pgbench_runner import PgBenchRunner
from reward import BenchmarkMetrics, RawScoreCalculator
from .action_space import ActionSpace
from .db_snapshot import reset_to_snapshot
from .state_builder import StateBuilder
from .types import EnvironmentConfig

class PostgresEnv(gym.Env):
    """One episode starts at a snapshot and ends after ``max_steps`` real actions."""
    metadata={"render_modes": []}
    def __init__(self, config: EnvironmentConfig | None=None, *, runner: PgBenchRunner | None=None, restore_on_reset: bool | None=None) -> None:
        super().__init__(); self.config=config or EnvironmentConfig(); self.action_space_engine=ActionSpace(); self.state_builder=StateBuilder(); self.runner=runner or PgBenchRunner()
        self.restore_on_reset=self.config.restore_on_reset if restore_on_reset is None else restore_on_reset; self.conn: Any | None=None; self.baseline: BenchmarkMetrics | None=None; self.steps=0
    def _connect(self) -> None:
        if psycopg is None: raise RuntimeError("Install psycopg[binary] to use PostgresEnv")
        self.close()
        self.conn=psycopg.connect(host=self.config.host,port=self.config.port,dbname=self.config.database,user=self.config.user,password=self.config.password)
    def reset(self, *, seed: int | None=None, options: Mapping[str, Any] | None=None):
        super().reset(seed=seed)
        # A prior episode connection would prevent dropdb during snapshot restoration.
        self.close()
        if self.restore_on_reset:
            reset_to_snapshot(self.config.container_name, self.config.snapshot_path)
        self._connect()
        self.steps = 0
        self.baseline = self.runner.run(self.config.workload, self.config.benchmark_clients, self.config.benchmark_seconds)
        self.state_builder.add_benchmark_result(self.baseline.__dict__)
        return self.state_builder.build_state(self.conn)
    def step(self, action: Mapping[str, Any]):
        if self.conn is None or self.baseline is None: raise RuntimeError("Call reset() before step()")
        before=self.baseline; state_before=self.state_builder.build_state(self.conn)
        result=self.action_space_engine.execute_action(self.conn, action, state=state_before)
        current=self.runner.run(self.config.workload,self.config.benchmark_clients,self.config.benchmark_seconds) if result.success else BenchmarkMetrics(0,0,0,False,error=result.message)
        reward=RawScoreCalculator().compute(before,current); self.state_builder.add_benchmark_result(current.__dict__); self.steps += 1
        state=self.state_builder.build_state(self.conn); terminated=self.steps >= self.config.max_steps; info={"action":result,"metrics":current,"reward_components":dict(reward.components),"raw_score":reward}
        return state,float(reward.score),terminated,info
    def evaluate_candidate(self, action: Mapping[str, Any]) -> tuple[float, BenchmarkMetrics]:
        """Score a GRPO candidate without changing the database persistently.

        Indexes retain the existing HypoPG + workload measurement path and ``no_op``
        retains a normal workload measurement.  PostgreSQL cannot safely expose an
        uncommitted DDL/configuration change to the separate pgbench connection (and
        ``VACUUM`` cannot run in a rollback transaction), so remaining actions use the
        conservative catalog/workload estimate returned by :meth:`_estimate_candidate`.
        The estimate is converted to ``BenchmarkMetrics`` and scored by the ordinary
        raw-score calculator, keeping GRPO candidates on the same reward scale.
        """
        if self.conn is None or self.baseline is None:
            raise RuntimeError("Call reset() before evaluate_candidate()")
        state = self.state_builder.build_state(self.conn)
        try:
            candidate = self.action_space_engine.validate(action, state).as_dict()
        except ValueError as exc:
            failed = BenchmarkMetrics(0, 0, 0, success=False, error=str(exc))
            return float(RawScoreCalculator().compute(self.baseline, failed).score), failed
        if candidate["type"] not in {"create_index", "no_op"}:
            current = self._estimate_candidate(candidate, state, self.baseline)
            return float(RawScoreCalculator().compute(self.baseline, current).score), current
        if candidate["type"] == "no_op":
            current = self.runner.run(self.config.workload, self.config.benchmark_clients, self.config.benchmark_seconds)
        else:
            result = self.action_space_engine.execute_action(self.conn, candidate, state=state, hypothetical=True)
            current = self.runner.run(self.config.workload, self.config.benchmark_clients, self.config.benchmark_seconds) if result.success else BenchmarkMetrics(0, 0, 0, success=False, error=result.message)
            with self.conn.cursor() as cursor:
                cursor.execute("SELECT hypopg_reset()")
            self.conn.commit()
        return float(RawScoreCalculator().compute(self.baseline, current).score), current

    @staticmethod
    def _estimate_candidate(action: Mapping[str, Any], state: Mapping[str, Any], baseline: BenchmarkMetrics) -> BenchmarkMetrics:
        """Return a conservative, non-mutating workload estimate for non-index actions.

        Factors use only the observation captured before ranking: dead-tuple fraction
        for maintenance, cache misses and requested delta for cache, scan mix for
        index removal, table size/query references for partitioning and materialized
        views, and query cost for parallelism.  They are deliberately capped at 15% so
        estimated actions cannot swamp measured HypoPG/no-op candidates.
        """
        kind = str(action.get("type", ""))
        tables = {str(row.get("table")): row for row in state.get("table_statistics", [])}
        queries = list(state.get("query_statistics", []))
        cache = state.get("cache_statistics", {})
        impact = 0.0  # positive means lower latency / higher throughput

        def table_pressure(table: object) -> tuple[float, float, float]:
            row = tables.get(str(table), {})
            live, dead = float(row.get("live_rows", 0) or 0), float(row.get("dead_rows", 0) or 0)
            scans = float(row.get("sequential_scans", 0) or 0) + float(row.get("index_scans", 0) or 0)
            return live, dead / max(live, 1.0), scans

        if kind == "vacuum":
            _, dead_fraction, _ = table_pressure(action.get("table"))
            impact = min(.15, .02 + .60 * dead_fraction)
        elif kind == "analyze":
            live, _, scans = table_pressure(action.get("table"))
            row = tables.get(str(action.get("table")), {})
            # ``n_tup_ins`` is cumulative since statistics reset, so it made fresh
            # snapshot tables look perpetually stale.  PostgreSQL's n_mod_since_analyze
            # is the relevant signal for whether a new ANALYZE can improve plans.
            modified_since_analyze = float(row.get("modifications_since_analyze", 0) or 0)
            staleness = modified_since_analyze / max(live, 1.0)
            scan_relevance = min(1.0, scans / 1_000.0)
            impact = min(.08, .04 * min(1.0, staleness / .10) * scan_relevance)
        elif kind == "set_cache_size":
            miss_ratio = 1.0 - float(cache.get("cache_hit_ratio", 0.0) or 0.0)
            delta = float(action.get("delta_mb", 0) or 0)
            impact = min(.12, miss_ratio * min(abs(delta) / 512.0, 1.0) * .12) * (1 if delta >= 0 else -1)
        elif kind == "toggle_parallel_execution":
            expensive = sum(float(query.get("calls", 0) or 0) * float(query.get("average_execution_time_ms", 0) or 0) for query in queries)
            enabled = bool(action.get("enabled"))
            impact = min(.10, .01 + expensive / 100000.0) if enabled else (-.03 if expensive > 1000 else .01)
        elif kind == "partition_table":
            live, _, scans = table_pressure(action.get("table"))
            referenced = sum(float(query.get("calls", 0) or 0) for query in queries if str(action.get("table", "")).lower() in str(query.get("query", "")).lower())
            impact = min(.12, .01 + min(live / 1_000_000, .06) + min(scans / 100_000, .03) + min(referenced / 10_000, .02))
        elif kind == "create_materialized_view":
            query_text = str(action.get("query", "")).lower()
            reuse = sum(float(query.get("calls", 0) or 0) * float(query.get("average_execution_time_ms", 0) or 0)
                        for query in queries if query_text and query_text[:40] in str(query.get("query", "")).lower())
            impact = min(.15, .01 + reuse / 100000.0)
        elif kind == "drop_index":
            index = next((item for item in state.get("indexes", []) if item.get("index") == action.get("index_name")), {})
            table = index.get("table", "")
            _, _, scans = table_pressure(table)
            impact = -min(.15, .02 + scans / 100_000.0)
        else:
            # This is only reachable for a future schema-valid action type.
            impact = -.01

        impact = max(-.15, min(.15, impact))
        return BenchmarkMetrics(
            tps=max(0.01, baseline.tps * (1.0 + impact)),
            latency_avg=max(.01, baseline.latency_avg * (1.0 - impact)),
            latency_p95=max(.01, baseline.latency_p95 * (1.0 - impact)),
            cpu_pct=baseline.cpu_pct, memory_pct=baseline.memory_pct,
            disk_io=baseline.disk_io,
        )
    def close(self) -> None:
        if self.conn: self.conn.close(); self.conn=None
