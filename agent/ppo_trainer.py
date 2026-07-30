"""Minimal reproducible single-trajectory PPO trainer."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

from envs.state_builder import state_to_prompt
from .rollout_buffer import RolloutBuffer, Transition


class PPOTrainer:
    def __init__(self, env: Any, policy: Any, clip_epsilon: float = .2, *, learning_rate: float = 1e-4,
                 seed: int = 0, checkpoint_dir: str | Path = "checkpoints") -> None:
        self.env, self.policy, self.clip_epsilon, self.learning_rate = env, policy, float(clip_epsilon), float(learning_rate)
        self.buffer, self.seed, self.rng, self.checkpoint_dir = RolloutBuffer(), int(seed), random.Random(seed), Path(checkpoint_dir)

    @classmethod
    def from_config(cls, env: Any, policy: Any, config: Mapping[str, Any], **overrides: Any) -> "PPOTrainer":
        values = {key: config[key] for key in ("clip_epsilon", "learning_rate", "seed", "checkpoint_dir") if key in config}
        values.update(overrides)
        return cls(env, policy, **values)

    def train(self, episodes: int, dry_run: bool = False) -> list[float]:
        rewards: list[float] = []
        for episode in range(episodes):
            state = self.env.reset(); valid = self.env.action_space_engine.get_valid_actions(state)
            action = self.policy.propose_actions(state_to_prompt(state), 1, valid)[0]
            if dry_run:
                reward = float(sum(ord(char) for char in str(action)) % 17) / 100.0
            else:
                _, reward, _, _ = self.env.step(action)
            transition = Transition(dict(state), dict(action), float(reward), float(reward), group_id=episode, episode_id=episode, advantage=float(reward))
            self.buffer.add(transition); rewards.append(float(reward))
            try:
                self.policy.update([{"state": state, "action": action, "advantage": reward, "clip_epsilon": self.clip_epsilon, "learning_rate": self.learning_rate}])
            except NotImplementedError:
                pass
        return rewards
