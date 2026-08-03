import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from agent.policies.base_policy import TrainableActionSample
from agent.ppo_trainer import PPOTrainer


class _Actions:
    def get_valid_actions(self, state):
        return [{"type": "no_op"}]


class _Env:
    action_space_engine = _Actions()
    def reset(self):
        return {"table_statistics": [{"table": "film", "live_rows": 10}], "indexes": [],
                "index_candidates": [], "cache_statistics": {"cache_hit_ratio": .5}}


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional torch training dependency")
class PPOLearningTests(unittest.TestCase):
    def test_ppo_updates_actor_and_critic_parameters(self):
        import torch

        class _Actor(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.adapter_weight = torch.nn.Parameter(torch.tensor(0.0))

        class _Backend:
            def __init__(self):
                self._torch, self.model, self.optimizer, self._device = torch, _Actor(), None, torch.device("cpu")
            def train(self): self.model.train()
            def compute_log_probs(self, prompt, token_ids): return self.model.adapter_weight.repeat(len(token_ids))
            def optimizer_for(self, learning_rate):
                if self.optimizer is None: self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
                return self.optimizer
            def save_adapter(self, path): Path(path).mkdir(parents=True, exist_ok=True)

        class _Policy:
            def __init__(self): self.trainable_backend = _Backend()
            def propose_training_samples(self, prompt, k, valid):
                return [TrainableActionSample(valid[0], prompt, json.dumps(valid[0]), [1], 0.0)]

        with tempfile.TemporaryDirectory() as directory:
            policy = _Policy(); trainer = PPOTrainer(_Env(), policy, learning_rate=.1, checkpoint_dir=directory)
            actor_before = policy.trainable_backend.model.adapter_weight.detach().clone()
            trainer.train(1, dry_run=True)
            critic_before = [parameter.detach().clone() for parameter in trainer.critic.parameters()]
            trainer.train(1, dry_run=True)
            self.assertNotEqual(policy.trainable_backend.model.adapter_weight.item(), actor_before.item())
            self.assertTrue(any(not torch.equal(before, after) for before, after in zip(critic_before, trainer.critic.parameters())))
            self.assertTrue((Path(directory) / "ppo_critic.pt").is_file())
