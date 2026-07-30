"""Run a controlled Qwen-versus-GLM GRPO ablation."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT)) if str(ROOT) not in sys.path else None
from agent.grpo_trainer import GRPOTrainer
from experiments.ablation_utils import DryRunEnv,DryRunPolicy,load_yaml,seed_everything,write_results
from reward.river_calibration import calibrate_group
def run(episodes=2, seed=0, dry_run=False, output_dir: Path|None=None):
    output_dir=output_dir or ROOT/"experiments"/"ablation_llm_backbone"; config=load_yaml(ROOT/"configs/train_grpo.yaml"); outputs=[]
    for model, factory in (("qwen", "QwenPolicy"), ("glm", "GLMPolicy")):
        seed_everything(seed); env=DryRunEnv() if dry_run else __import__("envs.postgres_env",fromlist=["PostgresEnv"]).PostgresEnv(); policy=DryRunPolicy() if dry_run else getattr(__import__("agent.policies",fromlist=[factory]),factory)()
        target=output_dir/f"{model}_results"/"results.csv"
        try:
            trace=GRPOTrainer.from_config(env,policy,config,seed=seed,calibration=calibrate_group,log_path=target.parent/"trace.csv",checkpoint_dir=target.parent/"checkpoints").train(episodes,dry_run); write_results(target,model,trace,dry_run); outputs.append(target)
        finally: env.close()
    return outputs
def main():
    p=argparse.ArgumentParser(); p.add_argument("--episodes",type=int,default=2); p.add_argument("--seed",type=int,default=0); p.add_argument("--dry-run",action="store_true"); a=p.parse_args(); run(a.episodes,a.seed,a.dry_run)
if __name__=="__main__": main()
