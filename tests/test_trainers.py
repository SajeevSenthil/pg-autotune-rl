"""Trainer framework tests using deterministic, database-free collaborators."""
import tempfile
import unittest
from pathlib import Path

from agent.grpo_trainer import GRPOTrainer
from agent.ppo_trainer import PPOTrainer


class _Actions:
    def get_valid_actions(self, state):
        return [{"type": "no_op"}, {"type": "analyze", "table": "film"}]


class _Env:
    action_space_engine = _Actions()
    def reset(self):
        return {"table_statistics": [{"table": "film"}], "indexes": [], "index_candidates": []}


class _Policy:
    def propose_actions(self, prompt, k, valid):
        return [valid[index % len(valid)] for index in range(k)]
    def update(self, batch):
        self.batch = batch
        return {"updated": 1.0}


class TrainerTests(unittest.TestCase):
    def test_grpo_dry_run_writes_trace_checkpoint_and_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = GRPOTrainer(_Env(), _Policy(), 2, Path(directory) / "trace.csv", checkpoint_dir=Path(directory) / "checkpoints")
            trace = trainer.train(2, dry_run=True)
            self.assertEqual(len(trace), 2)
            self.assertNotEqual(trace[0]["raw_reward"], trace[0]["calibrated_reward"])
            self.assertEqual(len(trainer.buffer.groups()), 2)
            self.assertTrue((Path(directory) / "checkpoints" / "grpo_latest.json").is_file())
    def test_ppo_dry_run_collects_single_trajectory(self):
        trainer = PPOTrainer(_Env(), _Policy())
        self.assertEqual(len(trainer.train(3, dry_run=True)), 3)
        self.assertEqual(len(trainer.buffer.transitions), 3)
