"""Run a configured PPO or GRPO experiment."""
from __future__ import annotations
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Permit the documented ``python scripts/run_training.py`` invocation from a checkout.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.grpo_trainer import GRPOTrainer
from agent.ppo_trainer import PPOTrainer
from agent.policies import QwenPolicy, GLMPolicy
from envs.postgres_env import PostgresEnv
from envs.types import EnvironmentConfig
from scripts.experiment_output import RecordingEnv, write_real_run
from scripts.experiment_report import write_experiment_report


def _progress_reporter(total_episodes: int):
    """Return a flushed, terminal-friendly reporter without affecting training."""
    started: dict[int, float] = {}

    def report(stage: str, episode: int, details: dict) -> None:
        current = episode + 1
        prefix = f"[Episode {current}/{total_episodes}]"
        if stage == "starting":
            started[episode] = time.monotonic()
            print(f"{prefix} Starting...", flush=True)
        elif stage == "generating":
            print(f"{prefix} Generating candidates...", flush=True)
        elif stage == "evaluating":
            print(f"{prefix} Evaluating candidates...", flush=True)
        elif stage == "updating":
            print(f"{prefix} Updating GRPO...", flush=True)
        elif stage == "complete":
            finished = time.monotonic()
            elapsed = finished - started.pop(episode, finished)
            bar_width = 10
            complete = round(bar_width * current / total_episodes) if total_episodes else bar_width
            bar = "█" * complete + "░" * (bar_width - complete)
            action = details.get("action", {})
            loss = details.get("grpo_loss")
            loss_text = "n/a" if loss is None else f"{float(loss):.6g}"
            print(f"[{bar}] {current}/{total_episodes} {prefix} ✓ Complete | action={action} | "
                  f"raw reward={float(details['raw_reward']):.6g} | calibrated reward={float(details['calibrated_reward']):.6g} | "
                  f"GRPO loss={loss_text} | elapsed={elapsed:.2f}s", flush=True)

    return report


def _load_yaml(path: Path) -> dict:
    """Read the project's flat YAML configuration without requiring PyYAML in dry-run."""
    started_at = datetime.now(timezone.utc)
    started_timer = time.monotonic()
    try:
        import yaml
        return yaml.safe_load(path.read_text()) or {}
    except ImportError:
        values = {}
        for line in path.read_text().splitlines():
            if ":" not in line or line.lstrip().startswith("#"):
                continue
            key, value = (part.strip() for part in line.split(":", 1))
            try:
                values[key] = int(value)
            except ValueError:
                try:
                    values[key] = float(value)
                except ValueError:
                    values[key] = value
        return values


class _DryRunEnv:
    """Database-free environment used only to verify trainer wiring."""
    def __init__(self) -> None:
        from envs.action_space import ActionSpace
        self.action_space_engine = ActionSpace()
    def reset(self):
        return {"table_statistics": [{"table": "film"}], "indexes": [],
                "index_candidates": [{"table": "film", "column": "description"}]}
    def close(self):
        pass


class _DryRunPolicy:
    """Deterministic action sampler; it never contacts a model provider."""
    def propose_actions(self, state_prompt, k, valid_actions):
        return [dict(valid_actions[index % len(valid_actions)]) for index in range(k)]
    def update(self, batch):
        return {"dry_run": 1.0}
def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--model",choices=("qwen","glm"),required=True); parser.add_argument("--trainer",choices=("grpo","ppo"),default="grpo"); parser.add_argument("--episodes",type=int); parser.add_argument("--dry-run",action="store_true"); parser.add_argument("--output-dir", type=Path); args=parser.parse_args()
    if args.dry_run and args.output_dir:
        parser.error("--output-dir is reserved for real experiment artifacts; omit --dry-run")
    cfg=_load_yaml(Path(f"configs/train_{args.trainer}.yaml")); episodes=args.episodes or int(cfg["episodes"])
    env_cfg=EnvironmentConfig(**_load_yaml(Path("configs/env.yaml"))); policy=_DryRunPolicy() if args.dry_run else (QwenPolicy() if args.model=="qwen" else GLMPolicy()); base_env=_DryRunEnv() if args.dry_run else PostgresEnv(env_cfg); env=RecordingEnv(base_env) if args.output_dir else base_env
    try:
        progress = _progress_reporter(episodes)
        if args.trainer=="grpo":
            trainer=GRPOTrainer.from_config(env,policy,cfg,log_path=(args.output_dir / "trace.csv") if args.output_dir else f"logs/{args.model}/reward_trace.csv",checkpoint_dir=(args.output_dir / "checkpoint") if args.output_dir else f"checkpoints/{args.model}")
            trainer_rows=trainer.train(episodes,args.dry_run,progress_callback=progress)
        else: trainer=PPOTrainer.from_config(env,policy,cfg,checkpoint_dir=(args.output_dir / "checkpoint") if args.output_dir else f"checkpoints/{args.model}"); trainer_rows=trainer.train(episodes,args.dry_run,progress_callback=progress)
        if args.output_dir:
            write_real_run(args.output_dir, model=args.model, trainer_name=args.trainer, episodes=episodes, config=cfg, environment=base_env, trainer=trainer, events=env.events, trainer_rows=trainer_rows)
            if args.trainer == "grpo":
                write_experiment_report(args.output_dir, model=args.model, episodes=episodes, config=cfg,
                                        model_config=_load_yaml(Path(f"configs/models/{args.model}.yaml")),
                                        started_at=started_at.isoformat(), ended_at=datetime.now(timezone.utc).isoformat(),
                                        duration_seconds=time.monotonic() - started_timer)
    finally: env.close()
if __name__=="__main__": main()
