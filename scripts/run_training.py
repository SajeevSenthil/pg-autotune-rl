"""Run a configured PPO or GRPO experiment."""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml
from agent.grpo_trainer import GRPOTrainer
from agent.ppo_trainer import PPOTrainer
from agent.policies import QwenPolicy, GLMPolicy
from envs.postgres_env import PostgresEnv
from envs.types import EnvironmentConfig
def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--model",choices=("qwen","glm"),required=True); parser.add_argument("--trainer",choices=("grpo","ppo"),default="grpo"); parser.add_argument("--episodes",type=int); parser.add_argument("--dry-run",action="store_true"); args=parser.parse_args()
    cfg=yaml.safe_load(Path(f"configs/train_{args.trainer}.yaml").read_text()) or {}; episodes=args.episodes or int(cfg["episodes"])
    env_cfg=EnvironmentConfig(**(yaml.safe_load(Path("configs/env.yaml").read_text()) or {})); policy=QwenPolicy() if args.model=="qwen" else GLMPolicy(); env=PostgresEnv(env_cfg)
    try:
        if args.trainer=="grpo": GRPOTrainer(env,policy,int(cfg.get("group_size",4)),f"logs/{args.model}/reward_trace.csv").train(episodes,args.dry_run)
        else: PPOTrainer(env,policy,float(cfg.get("clip_epsilon",.2))).train(episodes)
    finally: env.close()
if __name__=="__main__": main()
