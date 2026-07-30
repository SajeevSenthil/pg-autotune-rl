"""Run a configured PPO or GRPO experiment."""
from __future__ import annotations
import argparse
import sys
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


def _load_yaml(path: Path) -> dict:
    """Read the project's flat YAML configuration without requiring PyYAML in dry-run."""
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
    parser=argparse.ArgumentParser(); parser.add_argument("--model",choices=("qwen","glm"),required=True); parser.add_argument("--trainer",choices=("grpo","ppo"),default="grpo"); parser.add_argument("--episodes",type=int); parser.add_argument("--dry-run",action="store_true"); args=parser.parse_args()
    cfg=_load_yaml(Path(f"configs/train_{args.trainer}.yaml")); episodes=args.episodes or int(cfg["episodes"])
    env_cfg=EnvironmentConfig(**_load_yaml(Path("configs/env.yaml"))); policy=_DryRunPolicy() if args.dry_run else (QwenPolicy() if args.model=="qwen" else GLMPolicy()); env=_DryRunEnv() if args.dry_run else PostgresEnv(env_cfg)
    try:
        if args.trainer=="grpo":
            trainer=GRPOTrainer.from_config(env,policy,cfg,log_path=f"logs/{args.model}/reward_trace.csv",checkpoint_dir=f"checkpoints/{args.model}")
            trainer.train(episodes,args.dry_run)
        else: PPOTrainer.from_config(env,policy,cfg,checkpoint_dir=f"checkpoints/{args.model}").train(episodes,args.dry_run)
    finally: env.close()
if __name__=="__main__": main()
