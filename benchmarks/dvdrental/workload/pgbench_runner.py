"""Cross-platform Docker-backed runner for the dvdrental pgbench workloads.

The implementation intentionally uses direct Docker commands instead of a shell.  This
makes the runner usable from native Windows Python as well as Linux and macOS.
"""

from __future__ import annotations

import csv
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from random import choice
from typing import Sequence

from reward.types import BenchmarkMetrics

_TPS_PATTERN = re.compile(r"^tps = ([0-9.]+).*$", re.MULTILINE)
_AVERAGE_PATTERN = re.compile(r"^latency average = ([0-9.]+) ms$", re.MULTILINE)


class PgBenchRunner:
    """Run a parameterized SQL workload with ``pgbench`` inside Docker."""

    def __init__(self, script_path: str | Path | None = None):
        """Create a runner.

        ``script_path`` is retained for compatibility with the previous wrapper.  A
        file value selects its parent as the workload directory; a directory value is
        used directly.
        """
        default_directory = Path(__file__).resolve().parent
        supplied = Path(script_path) if script_path is not None else default_directory
        self.workload_dir = supplied if supplied.is_dir() else supplied.parent
        self.container_name = "pg-autotune-rl"

    @staticmethod
    def _run(command: Sequence[str], *, error_message: str) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(list(command), capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(f"{error_message}\n\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}")
        return result

    @staticmethod
    def _parse_metrics(output: str, latency_logs: Sequence[Path]) -> dict[str, float]:
        tps_matches = _TPS_PATTERN.findall(output)
        average_matches = _AVERAGE_PATTERN.findall(output)
        samples: list[float] = []
        for path in latency_logs:
            for line in path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) >= 3:
                    try:
                        samples.append(float(fields[2]))
                    except ValueError:
                        continue
        if not tps_matches or not average_matches or not samples:
            raise RuntimeError(f"Unable to parse pgbench output:\n{output}")
        samples.sort()
        percentile_index = int((len(samples) - 1) * 0.95)
        return {
            "tps": float(tps_matches[-1]),
            "avg_latency_ms": float(average_matches[-1]),
            "p95_latency_ms": samples[percentile_index] / 1000,
        }

    def _sample_parameters(self) -> dict[str, str]:
        sample_file = self.workload_dir / "sample_values.csv"
        if not sample_file.is_file():
            raise FileNotFoundError("Missing sample_values.csv; run load_dvdrental.sh first.")
        with sample_file.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise RuntimeError("sample_values.csv contains no data rows")
        row = choice(rows)
        required = ("customer_id", "store_id", "overdue_days", "days_back", "result_limit")
        missing = [name for name in required if not row.get(name)]
        if missing:
            raise RuntimeError(f"sample_values.csv is missing values for: {', '.join(missing)}")
        return {name: row[name] for name in required}

    def run(self, workload: str = "lookup_customer_rentals.sql", clients: int = 4, seconds: int = 30) -> BenchmarkMetrics:
        """Run one workload and return the same metrics emitted by the old shell script."""
        workload_path = self.workload_dir / workload
        if Path(workload).name != workload or not workload_path.is_file():
            raise FileNotFoundError(f"Unknown workload: {workload}")
        if clients < 1 or seconds < 1:
            raise ValueError("clients and seconds must both be positive")

        container_name = self.container_name
        self._run(["docker", "container", "inspect", container_name], error_message="Run setup_docker_pg.sh first.")
        parameters = self._sample_parameters()
        run_id = f"phase0_{uuid.uuid4().hex}"
        remote_sql = f"/tmp/{workload_path.name}"
        remote_logs: list[str] = []
        copied_logs: list[Path] = []

        self._run(["docker", "cp", str(workload_path), f"{container_name}:{remote_sql}"], error_message="Unable to copy workload into Docker container.")
        try:
            result = self._run(
                [
                    "docker", "exec", container_name, "pgbench", "-n", "-r", "-l", "-U", "postgres", "-d", "dvdrental",
                    "-f", remote_sql, "-c", str(clients), "-T", str(seconds),
                    "-D", f"customer_id={parameters['customer_id']}", "-D", f"store_id={parameters['store_id']}",
                    "-D", f"overdue_days={parameters['overdue_days']}", "-D", f"days_back={parameters['days_back']}",
                    "-D", f"result_limit={parameters['result_limit']}", f"--log-prefix=/tmp/{run_id}",
                ],
                error_message="pgbench failed",
            )
            listing = self._run(
                ["docker", "exec", container_name, "find", "/tmp", "-maxdepth", "1", "-type", "f", "-name", f"{run_id}*"],
                error_message="Unable to locate pgbench latency logs",
            ).stdout.splitlines()
            remote_logs = [item.strip() for item in listing if item.strip()]
            with tempfile.TemporaryDirectory(prefix="pg-autotune-pgbench-") as temporary_directory:
                temporary_path = Path(temporary_directory)
                for index, remote_log in enumerate(remote_logs):
                    local_log = temporary_path / f"latency-{index}.log"
                    self._run(["docker", "cp", f"{container_name}:{remote_log}", str(local_log)], error_message="Unable to copy pgbench latency log")
                    copied_logs.append(local_log)
                metrics = self._parse_metrics(result.stdout + result.stderr, copied_logs)
        finally:
            # Direct rm avoids shell expansion; every discovered log is removed explicitly.
            self._run(["docker", "exec", container_name, "rm", "-f", remote_sql, *remote_logs], error_message="Unable to clean up pgbench temporary files")

        return BenchmarkMetrics(tps=metrics["tps"], latency_avg=metrics["avg_latency_ms"], latency_p95=metrics["p95_latency_ms"], success=True)
