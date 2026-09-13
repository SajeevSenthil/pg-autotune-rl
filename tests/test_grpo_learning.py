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
            self.assertEqual([item.candidate_token_ids for item in transitions], [[], []])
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
        self.assertTrue(stats["loss_requires_grad"])
        self.assertGreater(stats["grad_norm"], 0.0)
        self.assertEqual(stats["changed_parameter_tensors"], 1)
        self.assertGreater(stats["parameter_delta_norm"], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional torch training dependency")
    def test_grpo_update_uses_normalized_finite_candidate_policy(self):
        import torch
        from agent.policies.local_trainable_backend import LocalTrainablePolicyBackend

        class _TinyAdapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter_weight = torch.nn.Parameter(torch.tensor(0.0))

        backend = object.__new__(LocalTrainablePolicyBackend)
        backend._torch = torch; backend.model = _TinyAdapter(); backend.optimizer = None; backend.scheduler = None
        backend.compute_log_probs = lambda prompt, token_ids: backend.model.adapter_weight * torch.tensor(token_ids, dtype=torch.float32)
        before = backend.model.adapter_weight.detach().clone()
        stats = backend.update_grpo(
            [{"prompt": "state", "token_ids": [2], "candidate_token_ids": [[1], [2]],
              "sampling_temperature": 1.0, "old_log_prob": -0.69314718056, "advantage": 1.0}],
            clip_epsilon=0.2, learning_rate=0.1,
        )
        self.assertNotEqual(backend.model.adapter_weight.item(), before.item())
        self.assertAlmostEqual(stats["mean_ratio"], 1.0, places=5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional torch training dependency")
    def test_centered_grpo_loss_is_zero_but_has_a_gradient_and_updates_parameters(self):
        import torch
        from agent.policies.local_trainable_backend import LocalTrainablePolicyBackend

        class _TinyAdapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter_weight = torch.nn.Parameter(torch.tensor(0.0))

        backend = object.__new__(LocalTrainablePolicyBackend)
        backend._torch = torch; backend.model = _TinyAdapter(); backend.optimizer = None; backend.scheduler = None
        backend.compute_log_probs = lambda prompt, token_ids: backend.model.adapter_weight * torch.tensor(token_ids, dtype=torch.float32)
        stats = backend.update_grpo([
            {"prompt": "state", "token_ids": [1], "old_log_prob": 0.0, "advantage": 1.0},
            {"prompt": "state", "token_ids": [2], "old_log_prob": 0.0, "advantage": -1.0},
        ], clip_epsilon=0.2, learning_rate=0.1)
        self.assertEqual(stats["loss"], 0.0)
        self.assertTrue(stats["loss_requires_grad"])
        self.assertGreater(stats["grad_norm"], 0.0)
        self.assertEqual(stats["changed_parameter_tensors"], 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional torch training dependency")
    def test_subsequent_sampling_observes_the_updated_adapter_parameter(self):
        import torch
        from agent.policies.local_trainable_backend import LocalTrainablePolicyBackend

        class _TinyAdapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter_weight = torch.nn.Parameter(torch.tensor(0.0))

        backend = object.__new__(LocalTrainablePolicyBackend)
        backend._torch = torch; backend.model = _TinyAdapter(); backend.optimizer = None; backend.scheduler = None
        backend.compute_log_probs = lambda prompt, token_ids: backend.model.adapter_weight * torch.tensor(token_ids, dtype=torch.float32)
        before = backend.compute_log_probs("state", [2]).sum().item()
        backend.update_grpo([{"prompt": "state", "token_ids": [2], "old_log_prob": 0.0, "advantage": 1.0}], clip_epsilon=0.2, learning_rate=0.1)
        after = backend.compute_log_probs("state", [2]).sum().item()
        self.assertNotEqual(before, after)
