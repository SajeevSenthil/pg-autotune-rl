"""Unit tests for shell-free pgbench output parsing."""
from pathlib import Path
import tempfile
import unittest

from benchmarks.dvdrental.workload.pgbench_runner import PgBenchRunner


class PgBenchRunnerTests(unittest.TestCase):
    def test_parse_metrics_matches_pgbench_json_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "latency.log"
            log.write_text("1 2 1000 4\n1 2 2000 4\n1 2 3000 4\n")
            metrics = PgBenchRunner._parse_metrics("latency average = 2.500 ms\ntps = 412.3 (without initial connection time)\n", [log])
        self.assertEqual(metrics, {"tps": 412.3, "avg_latency_ms": 2.5, "p95_latency_ms": 2.0})

    def test_rejects_path_traversal_workload_names(self):
        runner = PgBenchRunner()
        with self.assertRaises(FileNotFoundError):
            runner.run("../lookup_customer_rentals.sql")
