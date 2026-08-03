import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from agent.grpo_trainer import GRPOTrainer
from agent.policies.base_policy import TrainableActionSample


class _Actions:
    def get_valid_actions(self, state):
        return [{"type": "no_op"}, {"type": "analyze", "table": "film"}]


class _Env:
    action_space_engine = _Actions()
    def reset(self):
        return {"table_statistics": [{"table": "film"}], "indexes": [], "index_candidates": []}


class _Backend:
    def __init__(self):
        self.batch = None
    def update_grpo(self, batch, **kwargs):
        self.batch = batch
        return {"loss": 0.25}
    def save_adapter(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


class _TrainablePolicy:
    def __init__(self):
        self.trainable_backend = _Backend()
    def propose_training_samples(self, prompt, k, valid):
        return [
            TrainableActionSample(dict(valid[index]), prompt, json.dumps(valid[index], separators=(",", ":")), [index + 1], -0.5 - index)
            for index in range(k)
        ]


class GRPOLearningTests(unittest.TestCase):
    def test_training_rollout_preserves_completion_tokens_and_old_log_prob(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = _TrainablePolicy()
            trainer = GRPOTrainer(_Env(), policy, 2, Path(directory) / "trace.csv", checkpoint_dir=Path(directory) / "checkpoint")
            trainer.train(1, dry_run=True)
            transitions = trainer.buffer.transitions
            self.assertEqual([item.completion for item in transitions], ['{"type":"no_op"}', '{"type":"analyze","table":"film"}'])
            self.assertEqual([item.token_ids for item in transitions], [[1], [2]])
            self.assertEqual([item.log_prob for item in transitions], [-0.5, -1.5])
            self.assertEqual(policy.trainable_backend.batch[0]["old_log_prob"], -0.5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional torch training dependency")
    def test_grpo_update_changes_trainable_adapter_parameter(self):
        import torch
        from agent.policies.local_trainable_backend import LocalTrainablePolicyBackend

        class _TinyAdapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter_weight = torch.nn.Parameter(torch.tensor(0.0))

        backend = object.__new__(LocalTrainablePolicyBackend)
        backend._torch = torch
        backend.model = _TinyAdapter()
        backend.optimizer = None
        backend.scheduler = None
        backend.compute_log_probs = lambda prompt, token_ids: backend.model.adapter_weight.repeat(len(token_ids))
        before = backend.model.adapter_weight.detach().clone()
        stats = backend.update_grpo(
            [{"prompt": "state", "token_ids": [1], "old_log_prob": 0.0, "advantage": 1.0}],
            clip_epsilon=0.2, learning_rate=0.1,
        )
        self.assertNotEqual(backend.model.adapter_weight.item(), before.item())
        self.assertIn("loss", stats)
