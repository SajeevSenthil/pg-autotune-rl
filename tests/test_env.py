"""Unit coverage for state presentation and action filtering."""
import unittest

from envs.action_space import ActionSpace
from envs.state_builder import state_to_prompt


class EnvironmentUnitTests(unittest.TestCase):
    def test_valid_actions_exclude_documented_index_candidates(self):
        state = {
            "table_statistics": [{"table": "film"}],
            "indexes": [],
            "index_candidates": [{"table": "film", "column": "title"}, {"table": "film", "column": "description"}],
        }
        actions = ActionSpace().get_valid_actions(state)
        self.assertIn({"type": "create_index", "table": "film", "column": "description"}, actions)
        self.assertNotIn({"type": "create_index", "table": "film", "column": "title"}, actions)

    def test_valid_actions_prioritize_observed_maintenance_and_scan_heavy_indexes(self):
        state = {
            "table_statistics": [
                {"table": "idle", "dead_rows": 0, "modifications_since_analyze": 0, "sequential_scans": 1},
                {"table": "busy", "dead_rows": 5, "modifications_since_analyze": 10, "sequential_scans": 100},
            ],
            "indexes": [],
            "index_candidates": [{"table": "idle", "column": "name"}, {"table": "busy", "column": "name"}],
        }
        actions = ActionSpace().get_valid_actions(state)
        self.assertNotIn({"type": "analyze", "table": "idle"}, actions)
        self.assertIn({"type": "vacuum", "table": "busy"}, actions)
        self.assertIn({"type": "analyze", "table": "busy"}, actions)
        self.assertLess(actions.index({"type": "create_index", "table": "busy", "column": "name"}), actions.index({"type": "create_index", "table": "idle", "column": "name"}))

    def test_state_prompt_is_bounded_and_contains_core_features(self):
        state = {
            "cache_statistics": {"cache_hit_ratio": .9, "blocks_read": 1, "blocks_hit": 9},
            "table_statistics": [{"table": "film", "live_rows": 1000, "dead_rows": 0, "sequential_scans": 1, "index_scans": 2}],
            "indexes": [{"table": "film", "index": "film_pkey"}],
            "query_statistics": [{"calls": 7, "average_execution_time_ms": 1.5, "query": "SELECT * FROM film"}],
            "recent_benchmarks": [{"tps": 10, "latency_avg": 2, "latency_p95": 4}],
        }
        prompt = state_to_prompt(state)
        self.assertIn("Cache:", prompt)
        self.assertIn("Tables:", prompt)
        self.assertIn("Frequent queries:", prompt)
        self.assertLessEqual(len(prompt.split()), 760)
