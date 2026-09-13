"""Unit tests for non-mutating GRPO candidate estimates."""
import unittest

from envs.postgres_env import PostgresEnv
from reward import BenchmarkMetrics, RawScoreCalculator


class CandidateScoringTests(unittest.TestCase):
    def setUp(self):
        self.baseline = BenchmarkMetrics(100.0, 20.0, 35.0, cpu_pct=30.0, memory_pct=40.0, disk_io=5.0)
        self.state = {
            "cache_statistics": {"cache_hit_ratio": .70},
            "table_statistics": [
                {"table": "rental", "live_rows": 100_000, "dead_rows": 20_000,
                 "sequential_scans": 5_000, "index_scans": 20_000,
                 "inserts": 4_000, "updates": 3_000, "deletes": 2_000,
                 "modifications_since_analyze": 9_000},
            ],
            "indexes": [{"table": "rental", "index": "rl_idx_rental_customer_id"}],
            "query_statistics": [{"query": "SELECT * FROM rental WHERE customer_id = $1", "calls": 500,
                                  "average_execution_time_ms": 30.0}],
        }

    def test_every_non_index_action_gets_a_finite_non_baseline_estimate(self):
        actions = [
            {"type": "drop_index", "index_name": "rl_idx_rental_customer_id"},
            {"type": "partition_table", "table": "rental", "key_column": "customer_id"},
            {"type": "set_cache_size", "delta_mb": 256},
            {"type": "toggle_parallel_execution", "enabled": True},
            {"type": "create_materialized_view", "name": "rental_lookup", "query": "SELECT * FROM rental WHERE customer_id = $1"},
            {"type": "vacuum", "table": "rental"},
            {"type": "analyze", "table": "rental"},
        ]
        for action in actions:
            with self.subTest(action=action["type"]):
                estimated = PostgresEnv._estimate_candidate(action, self.state, self.baseline)
                self.assertTrue(estimated.success)
                self.assertNotEqual((estimated.tps, estimated.latency_avg), (self.baseline.tps, self.baseline.latency_avg))
                self.assertNotEqual(RawScoreCalculator().compute(self.baseline, estimated).score, 0.0)

    def test_estimation_does_not_mutate_observation_or_baseline(self):
        before_state = repr(self.state)
        before_baseline = self.baseline
        PostgresEnv._estimate_candidate({"type": "vacuum", "table": "rental"}, self.state, self.baseline)
        self.assertEqual(repr(self.state), before_state)
        self.assertEqual(self.baseline, before_baseline)

    def test_analyze_estimate_uses_modifications_since_analyze_not_lifetime_inserts(self):
        stale = PostgresEnv._estimate_candidate({"type": "analyze", "table": "rental"}, self.state, self.baseline)
        fresh_state = {**self.state, "table_statistics": [{**self.state["table_statistics"][0], "modifications_since_analyze": 0}]}
        fresh = PostgresEnv._estimate_candidate({"type": "analyze", "table": "rental"}, fresh_state, self.baseline)
        self.assertGreater(RawScoreCalculator().compute(self.baseline, stale).score, 0.0)
        self.assertEqual(RawScoreCalculator().compute(self.baseline, fresh).score, 0.0)
