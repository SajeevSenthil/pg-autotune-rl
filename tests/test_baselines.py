"""Unit coverage for the lightweight Phase 5 baselines."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from baselines import default_postgres, ottertune_style, rule_based
from reward.types import BenchmarkMetrics
from scripts.evaluate import RESULT_FIELDS, write_result


class _FakeEnvironment:
    def __init__(self, state):
        self.state = state
        self.actions = []

    def reset(self):
        return self.state

    def step(self, action):
        self.actions.append(action)
        return self.state, 0.25, True, {"metrics": BenchmarkMetrics(100, 2, 3)}


class BaselineTests(unittest.TestCase):
    def test_default_postgres_resets_then_only_executes_no_op(self):
        env = _FakeEnvironment({})
        default_postgres.run(env)
        self.assertEqual(env.actions, [{"type": "no_op"}])

    def test_rule_based_indexes_frequent_unindexed_filter(self):
        state = {
            "indexes": [],
            "table_statistics": [{"table": "rental"}],
            "index_candidates": [{"table": "rental", "column": "return_date"}],
            "query_statistics": [{"calls": 12, "query": "SELECT * FROM rental r WHERE r.return_date IS NULL"}],
        }
        self.assertEqual(rule_based.choose_action(state), {"type": "create_index", "table": "rental", "column": "return_date"})

    def test_rule_based_ignores_infrequent_queries(self):
        state = {"indexes": [], "table_statistics": [{"table": "rental"}], "index_candidates": [{"table": "rental", "column": "return_date"}], "query_statistics": [{"calls": 9, "query": "SELECT * FROM rental WHERE return_date IS NULL"}]}
        self.assertEqual(rule_based.choose_action(state), {"type": "no_op"})

    def test_ottertune_uses_cosine_nearest_configuration(self):
        state = {"query_statistics": [{"calls": 8, "query": "SELECT * FROM rental WHERE return_date IS NULL"}]}
        repository = (
            {"fingerprint": {"select rental where return_date": 1.0}, "configuration": {"type": "no_op"}},
            {"fingerprint": {"select payment where payment_date": 1.0}, "configuration": {"type": "analyze", "table": "payment"}},
        )
        self.assertEqual(ottertune_style.nearest_configuration(state, repository), {"type": "no_op"})
        self.assertAlmostEqual(ottertune_style.cosine_similarity({"a": 1}, {"a": 3}), 1.0)

    def test_ottertune_only_applies_a_currently_valid_recommendation(self):
        state = {"indexes": [], "table_statistics": [{"table": "rental"}], "index_candidates": [{"table": "rental", "column": "return_date"}], "query_statistics": [{"calls": 8, "query": "SELECT * FROM rental WHERE return_date IS NULL"}]}
        self.assertEqual(ottertune_style.choose_action(state), {"type": "create_index", "table": "rental", "column": "return_date"})

    def test_evaluation_writer_uses_common_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            write_result("default_postgres", 0.0, BenchmarkMetrics(100, 2, 3), path)
            rows = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(tuple(rows[0].split(",")), RESULT_FIELDS)
        self.assertTrue(rows[1].startswith("default_postgres,2,100,"))

