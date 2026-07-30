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
        """Score a candidate without persisting it, using HypoPG when available.

        HypoPG only models indexes.  Other side-effecting actions intentionally receive
        the untouched-baseline estimate; this avoids executing an irreversible action
        merely to fill a GRPO group.
        """
        if self.conn is None or self.baseline is None:
            raise RuntimeError("Call reset() before evaluate_candidate()")
        if action.get("type") not in {"create_index", "no_op"}:
            # TODO(plan): the plan specifies HypoPG only for indexes and gives no safe
            # estimator for cache, DDL, or maintenance actions.
            return 0.0, self.baseline
        state = self.state_builder.build_state(self.conn)
        if action.get("type") == "no_op":
            current = self.runner.run(self.config.workload, self.config.benchmark_clients, self.config.benchmark_seconds)
        else:
            result = self.action_space_engine.execute_action(self.conn, action, state=state, hypothetical=True)
            current = self.runner.run(self.config.workload, self.config.benchmark_clients, self.config.benchmark_seconds) if result.success else BenchmarkMetrics(0, 0, 0, success=False, error=result.message)
            with self.conn.cursor() as cursor:
                cursor.execute("SELECT hypopg_reset()")
            self.conn.commit()
        return float(RawScoreCalculator().compute(self.baseline, current).score), current
    def close(self) -> None:
        if self.conn: self.conn.close(); self.conn=None
