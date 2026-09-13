"""Configurable, reproducible GRPO training orchestration.

The policy adapters deliberately do not pretend hosted inference APIs support local
gradient updates.  When a trainable policy supplies ``update``, this trainer passes it
the clipped-objective batch; otherwise it still creates auditable rollouts and traces.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Callable, Mapping

from envs.state_builder import state_to_prompt
from reward import RawScoreCalculator
from reward.river_calibration import calibrate_group

from .rollout_buffer import RolloutBuffer, Transition


class GRPOTrainer:
    def __init__(self, env: Any, policy: Any, group_size: int = 4,
                 log_path: str | Path = "reward_trace.csv", *, clip_epsilon: float = .2,
                 learning_rate: float = 1e-4, seed: int = 0,
                 checkpoint_dir: str | Path = "checkpoints", calibration=calibrate_group) -> None:
        if group_size < 1:
            raise ValueError("group_size must be positive")
        self.env, self.policy, self.group_size = env, policy, group_size
        self.clip_epsilon, self.learning_rate, self.calibration = float(clip_epsilon), float(learning_rate), calibration
        self.buffer, self.log_path = RolloutBuffer(), Path(log_path)
        self.diagnostics_path = self.log_path.with_name("grpo_diagnostics.jsonl")
        self.checkpoint_dir, self.seed = Path(checkpoint_dir), int(seed)
        self.rng = random.Random(self.seed)
        self.max_grad_norm = 1.0

    @classmethod
    def from_config(cls, env: Any, policy: Any, config: Mapping[str, Any], **overrides: Any) -> "GRPOTrainer":
        """Build a trainer from ``configs/train_grpo.yaml`` values."""
        values = {"group_size": config.get("group_size", 4), "clip_epsilon": config.get("clip_epsilon", .2),
                  "learning_rate": config.get("learning_rate", 1e-4), "seed": config.get("seed", 0),
                  "checkpoint_dir": config.get("checkpoint_dir", "checkpoints")}
        values.update(overrides)
        return cls(env, policy, **values)

    def _candidate_score(self, action: Mapping[str, Any], dry_run: bool) -> tuple[float, Mapping[str, float]]:
        if dry_run:
            # Stable synthetic scores exercise calibration without touching a database.
            ordinal = sum(ord(char) for char in json.dumps(action, sort_keys=True)) % 17
            return float(ordinal) / 100.0, {"tps": 100.0 + ordinal, "avg_latency_ms": 10.0 - ordinal / 10}
        evaluator = getattr(self.env, "evaluate_candidate", None)
        if evaluator is not None:
            raw, metrics = evaluator(action)
            return float(raw), metrics
        raise RuntimeError(
            "GRPO environments must implement evaluate_candidate(action) so candidate "
            "ranking cannot execute persistent database actions"
        )

    def _reward_components(self, metrics: Any) -> Mapping[str, float]:
        """Expose the existing raw-score decomposition for diagnostics only."""
        baseline = getattr(self.env, "baseline", None)
        if baseline is None:
            return {}
        try:
            return dict(RawScoreCalculator().compute(baseline, metrics).components)
        except (AttributeError, TypeError):
            return {}

    @staticmethod
    def _metrics_dict(metrics: Any) -> Mapping[str, float]:
        if isinstance(metrics, Mapping):
            return metrics
        return {"tps": float(getattr(metrics, "tps", 0.0)), "avg_latency_ms": float(getattr(metrics, "latency_avg", 0.0)),
                "cpu_pct": float(getattr(metrics, "cpu_pct", 0.0) or 0.0), "mem_pct": float(getattr(metrics, "memory_pct", 0.0) or 0.0)}

    def _update(self, group: list[Transition]) -> Mapping[str, float]:
        backend = getattr(self.policy, "trainable_backend", None)
        if backend is not None and all(item.token_ids for item in group):
            return dict(backend.update_grpo([
                {"prompt": item.prompt, "token_ids": item.token_ids, "old_log_prob": item.log_prob,
                 "advantage": item.advantage, "candidate_token_ids": item.candidate_token_ids,
                 "sampling_temperature": item.sampling_temperature} for item in group
            ], clip_epsilon=self.clip_epsilon, learning_rate=self.learning_rate, max_grad_norm=self.max_grad_norm))
        batch = [{"state": item.state, "action": item.action, "advantage": item.advantage,
                  "old_log_prob": item.log_prob, "clip_epsilon": self.clip_epsilon,
                  "learning_rate": self.learning_rate} for item in group]
        try:
            result = self.policy.update(batch)
            return dict(result or {})
        except NotImplementedError:
            return {}

    def _training_samples(self, state: Mapping[str, Any], valid: list[dict[str, Any]]) -> Any | None:
        sampler = getattr(self.policy, "propose_training_samples", None)
        if not callable(sampler):
            return None
        return sampler(state_to_prompt(state), self.group_size, valid)

    def train(self, episodes: int, dry_run: bool = False, *, resume: bool = False,
              before_episode: Callable[[int], None] | None = None,
              progress_callback: Callable[[str, int, Mapping[str, Any]], None] | None = None) -> list[dict[str, Any]]:
        if episodes < 0:
            raise ValueError("episodes must be non-negative")
        start = self.load_checkpoint() + 1 if resume else 0
        trace: list[dict[str, Any]] = []; diagnostics: list[dict[str, Any]] = []
        action_type_counts: dict[str, int] = {}
        for episode in range(start, start + episodes):
            if progress_callback is not None:
                progress_callback("starting", episode, {})
            if before_episode is not None:
                before_episode(episode)
            state = self.env.reset()
            valid = self.env.action_space_engine.get_valid_actions(state)
            if progress_callback is not None:
                progress_callback("generating", episode, {})
            samples = self._training_samples(state, valid)
            actions = [sample.action for sample in samples] if samples is not None else self.policy.propose_actions(state_to_prompt(state), self.group_size, valid)
            if progress_callback is not None:
                progress_callback("evaluating", episode, {})
            scores, metrics = zip(*(self._candidate_score(action, dry_run) for action in actions))
            components = [self._reward_components(metric) for metric in metrics]
            calibrated = self.calibration(scores)
            mean_reward = sum(calibrated) / len(calibrated)
            group = [Transition(dict(state), dict(action), raw, cal,
                                log_prob=float(sample.old_log_prob) if samples is not None else 0.0,
                                group_id=episode, episode_id=episode, advantage=cal - mean_reward,
                                prompt=sample.prompt if samples is not None else "",
                                completion=sample.completion if samples is not None else "",
                                token_ids=list(sample.token_ids) if samples is not None else [],
                                candidate_token_ids=[list(ids) for ids in sample.candidate_token_ids] if samples is not None else [],
                                sampling_temperature=float(sample.sampling_temperature) if samples is not None else 1.0)
                     for action, raw, cal, sample in zip(actions, scores, calibrated, samples or [None] * len(actions))]
            for item in group:
                self.buffer.add(item)
            selected = max(range(len(actions)), key=lambda index: (calibrated[index], -index))
            if not dry_run:
                self.env.reset()
                _, _, _, info = self.env.step(actions[selected])
                chosen_metrics = self._metrics_dict(info.get("metrics", {}))
            else:
                chosen_metrics = metrics[selected]
            if progress_callback is not None:
                progress_callback("updating", episode, {"action": actions[selected], "raw_reward": scores[selected],
                                                         "calibrated_reward": calibrated[selected]})
            update_stats = self._update(group)
            row = {"episode": episode, "raw_reward": scores[selected], "calibrated_reward": calibrated[selected],
                   "tps": chosen_metrics.get("tps", 0.0), "avg_latency_ms": chosen_metrics.get("avg_latency_ms", 0.0),
                   "cpu_pct": chosen_metrics.get("cpu_pct", 0.0), "mem_pct": chosen_metrics.get("mem_pct", 0.0)}
            trace.append(row)
            if progress_callback is not None:
                progress_callback("complete", episode, {"action": actions[selected], "raw_reward": scores[selected],
                                                         "calibrated_reward": calibrated[selected], "grpo_loss": update_stats.get("loss")})
            for action in actions:
                action_type = str(action.get("type", ""))
                action_type_counts[action_type] = action_type_counts.get(action_type, 0) + 1
            diagnostics.append({
                "episode": episode,
                "candidate_pool_size": len(valid),
                "candidates": [
                    {"index": index, "action": dict(action), "raw_reward": float(scores[index]),
                     "calibrated_reward": float(calibrated[index]), "advantage": float(group[index].advantage),
                     "reward_components": dict(components[index])}
                    for index, action in enumerate(actions)
                ],
                "selected_candidate_index": selected,
                "selected_action": dict(actions[selected]),
                "selected_raw_reward": float(scores[selected]),
                "selected_calibrated_reward": float(calibrated[selected]),
                "grpo_update": {name: update_stats.get(name) for name in (
                    "loss", "loss_requires_grad", "mean_ratio", "grad_norm",
                    "trainable_parameter_tensors", "nonzero_gradient_tensors",
                    "changed_parameter_tensors", "max_abs_parameter_delta", "parameter_delta_norm",
                )},
                "sampled_action_type_distribution": {
                    action_type: sum(1 for action in actions if action.get("type") == action_type)
                    for action_type in sorted({str(action.get("type", "")) for action in actions})
                },
                "cumulative_action_type_distribution": dict(sorted(action_type_counts.items())),
            })
            self.save_checkpoint(episode)
        self._write_trace(trace, append=resume)
        self._write_diagnostics(diagnostics, append=resume)
        return trace

    def save_checkpoint(self, episode: int) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        target = self.checkpoint_dir / "grpo_latest.json"
        backend = getattr(self.policy, "trainable_backend", None)
        adapter_path = self.checkpoint_dir / "adapter"
        if backend is not None:
            backend.save_adapter(adapter_path)
        target.write_text(json.dumps({"episode": episode, "seed": self.seed, "buffer": self.buffer.state_dict(), "adapter_path": str(adapter_path)}, sort_keys=True), encoding="utf-8")
        return target

    def load_checkpoint(self) -> int:
        target = self.checkpoint_dir / "grpo_latest.json"
        if not target.is_file():
            return -1
        checkpoint = json.loads(target.read_text(encoding="utf-8"))
        self.buffer.load_state_dict(checkpoint.get("buffer", {}))
        adapter_path = checkpoint.get("adapter_path")
        backend = getattr(self.policy, "trainable_backend", None)
        if backend is None and adapter_path and Path(adapter_path).is_dir():
            enable_backend = getattr(self.policy, "enable_trainable_backend", None)
            if callable(enable_backend):
                backend = enable_backend()
        if backend is not None and adapter_path and Path(adapter_path).is_dir():
            backend.load_adapter(adapter_path)
        return int(checkpoint["episode"])

    def _write_trace(self, rows: list[dict[str, Any]], *, append: bool) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not append or not self.log_path.exists()
        with self.log_path.open("a" if append else "w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=["episode", "raw_reward", "calibrated_reward", "tps", "avg_latency_ms", "cpu_pct", "mem_pct"])
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    def _write_diagnostics(self, rows: list[Mapping[str, Any]], *, append: bool) -> None:
        """Write detailed group observability without changing the CSV trace schema."""
        self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.diagnostics_path.open("a" if append else "w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, sort_keys=True) + "\n")
