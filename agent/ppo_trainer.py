"""Minimal reproducible single-trajectory PPO trainer."""
from __future__ import annotations

import random
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from envs.state_builder import state_to_prompt
from .ppo_critic import StateValueCritic
from .rollout_buffer import RolloutBuffer, Transition


class PPOTrainer:
    def __init__(self, env: Any, policy: Any, clip_epsilon: float = .2, *, learning_rate: float = 1e-4,
                 seed: int = 0, checkpoint_dir: str | Path = "checkpoints") -> None:
        self.env, self.policy, self.clip_epsilon, self.learning_rate = env, policy, float(clip_epsilon), float(learning_rate)
        self.buffer, self.seed, self.rng, self.checkpoint_dir = RolloutBuffer(), int(seed), random.Random(seed), Path(checkpoint_dir)
        self.critic: StateValueCritic | None = None
        self.critic_optimizer: Any | None = None
        self.scheduler: Any | None = None
        self.gamma, self.gae_lambda, self.value_coefficient, self.max_grad_norm = .99, .95, .5, 1.0

    @classmethod
    def from_config(cls, env: Any, policy: Any, config: Mapping[str, Any], **overrides: Any) -> "PPOTrainer":
        values = {key: config[key] for key in ("clip_epsilon", "learning_rate", "seed", "checkpoint_dir") if key in config}
        values.update(overrides)
        return cls(env, policy, **values)

    @staticmethod
    def compute_gae(rewards: list[float], values: list[float], dones: list[bool], *, gamma: float = .99,
                    gae_lambda: float = .95, next_value: float = 0.0) -> tuple[list[float], list[float]]:
        """Return generalized advantages and bootstrapped value targets."""
        advantages = [0.0] * len(rewards); running_advantage = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            following_value = next_value if index == len(rewards) - 1 else values[index + 1]
            nonterminal = 0.0 if dones[index] else 1.0
            delta = rewards[index] + gamma * following_value * nonterminal - values[index]
            running_advantage = delta + gamma * gae_lambda * nonterminal * running_advantage
            advantages[index] = running_advantage
        return advantages, [advantage + value for advantage, value in zip(advantages, values)]

    def set_scheduler(self, scheduler: Any | None) -> None:
        """Attach an optional scheduler stepped after each PPO optimizer update."""
        self.scheduler = scheduler

    def _training_samples(self, state: Mapping[str, Any], valid: list[dict[str, Any]]) -> Any | None:
        sampler = getattr(self.policy, "propose_training_samples", None)
        return sampler(state_to_prompt(state), 1, valid) if callable(sampler) else None

    def _ensure_critic(self, backend: Any) -> StateValueCritic:
        if self.critic is None:
            self.critic = StateValueCritic(device=backend._device)
            self.critic_optimizer = backend._torch.optim.AdamW(self.critic.parameters(), lr=self.learning_rate)
        return self.critic

    def _update_trainable(self, transition: Transition, value_target: float) -> Mapping[str, float]:
        backend = getattr(self.policy, "trainable_backend", None)
        if backend is None or not transition.token_ids:
            return {}
        critic = self._ensure_critic(backend); critic.train(); backend.train()
        actor_optimizer = backend.optimizer_for(self.learning_rate)
        actor_optimizer.zero_grad(set_to_none=True); self.critic_optimizer.zero_grad(set_to_none=True)
        new_log_prob = backend.compute_log_probs(transition.prompt, transition.token_ids).sum()
        ratio = backend._torch.exp(new_log_prob - transition.log_prob)
        advantage = backend._torch.as_tensor(transition.advantage, device=ratio.device)
        actor_loss = -backend._torch.minimum(ratio * advantage, backend._torch.clamp(
            ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon
        ) * advantage)
        prediction = critic.predict([transition.state])[0]
        target = backend._torch.as_tensor(value_target, dtype=prediction.dtype, device=prediction.device)
        value_loss = backend._torch.nn.functional.mse_loss(prediction, target)
        loss = actor_loss + self.value_coefficient * value_loss
        loss.backward()
        actor_parameters = [parameter for parameter in backend.model.parameters() if parameter.requires_grad]
        actor_norm = backend._torch.nn.utils.clip_grad_norm_(actor_parameters, self.max_grad_norm)
        critic_norm = backend._torch.nn.utils.clip_grad_norm_(list(critic.parameters()), self.max_grad_norm)
        actor_optimizer.step(); self.critic_optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return {"loss": float(loss.detach().item()), "actor_loss": float(actor_loss.detach().item()),
                "value_loss": float(value_loss.detach().item()), "ratio": float(ratio.detach().item()),
                "actor_grad_norm": float(actor_norm), "critic_grad_norm": float(critic_norm)}

    def save_checkpoint(self, episode: int) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        backend = getattr(self.policy, "trainable_backend", None)
        adapter_path = self.checkpoint_dir / "adapter"; critic_path = self.checkpoint_dir / "ppo_critic.pt"
        if backend is not None:
            backend.save_adapter(adapter_path)
        if self.critic is not None:
            self.critic.torch.save({"critic": self.critic.state_dict(), "optimizer": self.critic_optimizer.state_dict()}, critic_path)
        target = self.checkpoint_dir / "ppo_latest.json"
        target.write_text(json.dumps({"episode": episode, "buffer": self.buffer.state_dict(), "adapter_path": str(adapter_path),
                                      "critic_path": str(critic_path)}, sort_keys=True), encoding="utf-8")
        return target

    def load_checkpoint(self) -> int:
        target = self.checkpoint_dir / "ppo_latest.json"
        if not target.is_file():
            return -1
        checkpoint = json.loads(target.read_text(encoding="utf-8")); self.buffer.load_state_dict(checkpoint.get("buffer", {}))
        adapter_path = Path(checkpoint["adapter_path"])
        if adapter_path.is_dir():
            backend = getattr(self.policy, "trainable_backend", None) or self.policy.enable_trainable_backend()
            backend.load_adapter(adapter_path); critic = self._ensure_critic(backend)
            critic_path = Path(checkpoint["critic_path"])
            if critic_path.is_file():
                saved = critic.torch.load(critic_path, map_location=backend._device)
                critic.load_state_dict(saved["critic"]); self.critic_optimizer.load_state_dict(saved["optimizer"])
        return int(checkpoint["episode"])

    def train(self, episodes: int, dry_run: bool = False, *, resume: bool = False,
              progress_callback: Callable[[str, int, Mapping[str, Any]], None] | None = None) -> list[float]:
        rewards: list[float] = []
        start = self.load_checkpoint() + 1 if resume else 0
        for episode in range(start, start + episodes):
            if progress_callback is not None:
                progress_callback("starting", episode, {})
            state = self.env.reset(); valid = self.env.action_space_engine.get_valid_actions(state)
            if progress_callback is not None:
                progress_callback("generating", episode, {})
            samples = self._training_samples(state, valid)
            sample = samples[0] if samples is not None else None
            action = sample.action if sample is not None else self.policy.propose_actions(state_to_prompt(state), 1, valid)[0]
            if progress_callback is not None:
                progress_callback("evaluating", episode, {})
            if dry_run:
                reward = float(sum(ord(char) for char in str(action)) % 17) / 100.0; done = True
            else:
                _, reward, done, _ = self.env.step(action)
                # This trainer currently resets after one action, so each stored rollout is terminal.
                done = True
            backend = getattr(self.policy, "trainable_backend", None)
            value = float(self._ensure_critic(backend).predict([state])[0].detach().item()) if backend is not None and sample is not None else 0.0
            advantages, returns = self.compute_gae([float(reward)], [value], [done], gamma=self.gamma, gae_lambda=self.gae_lambda)
            transition = Transition(dict(state), dict(action), float(reward), float(reward),
                                    log_prob=float(sample.old_log_prob) if sample is not None else 0.0,
                                    group_id=episode, episode_id=episode, advantage=advantages[0],
                                    prompt=sample.prompt if sample is not None else "",
                                    completion=sample.completion if sample is not None else "",
                                    token_ids=list(sample.token_ids) if sample is not None else [])
            self.buffer.add(transition); rewards.append(float(reward))
            if progress_callback is not None:
                progress_callback("updating", episode, {"action": action, "raw_reward": reward, "calibrated_reward": reward})
            update_stats = {}
            if sample is not None:
                update_stats = self._update_trainable(transition, returns[0])
            else:
                try: update_stats = self.policy.update([{"state": state, "action": action, "advantage": advantages[0], "clip_epsilon": self.clip_epsilon, "learning_rate": self.learning_rate}]) or {}
                except NotImplementedError: pass
            if progress_callback is not None:
                progress_callback("complete", episode, {"action": action, "raw_reward": reward,
                                                         "calibrated_reward": reward, "grpo_loss": update_stats.get("loss")})
            self.save_checkpoint(episode)
        return rewards
