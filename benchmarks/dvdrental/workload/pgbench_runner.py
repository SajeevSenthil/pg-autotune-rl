"""
benchmarks/dvdrental/workload/pgbench_runner.py

Python wrapper around run_pgbench.sh.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from reward.types import BenchmarkMetrics


class PgBenchRunner:
    def __init__(self, script_path: str | Path | None = None):
        if script_path is None:
            script_path = (
                Path(__file__).resolve().parent / "run_pgbench.sh"
            )
        self.script_path = Path(script_path)

    def run(self, workload: str = "lookup_customer_rentals.sql", clients: int = 4, seconds: int = 30) -> BenchmarkMetrics:
        if not self.script_path.exists():
            raise FileNotFoundError(
                f"pgbench script not found: {self.script_path}"
            )

        result = subprocess.run(
            ["bash", str(self.script_path), workload, str(clients), str(seconds)],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"pgbench failed\n\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
            )

        try:
            metrics = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"run_pgbench.sh did not return valid JSON.\nOutput:\n{result.stdout}"
            ) from exc

        return BenchmarkMetrics(
            tps=float(metrics["tps"]),
            latency_avg=float(metrics["avg_latency_ms"]),
            latency_p95=float(metrics["p95_latency_ms"]),
            success=True,
        )
