"""Run the RiVER-versus-naive reward-calibration ablation."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None
from agent.grpo_trainer import GRPOTrainer
from experiments.ablation_utils import DryRunEnv, DryRunPolicy, load_yaml, seed_everything, write_results
from reward.river_calibration import calibrate_group, calibrate_naive

def run(episodes=2, seed=0, dry_run=False, output_dir: Path | None=None):
    output_dir = output_dir or ROOT / "experiments" / "ablation_reward_calibration"; config = load_yaml(ROOT / "configs/train_grpo.yaml"); results=[]
    for condition, calibration in (("river", calibrate_group), ("naive", calibrate_naive)):
        seed_everything(seed); env = DryRunEnv() if dry_run else __import__("envs.postgres_env", fromlist=["PostgresEnv"]).PostgresEnv(); policy = DryRunPolicy() if dry_run else __import__("agent.policies", fromlist=["QwenPolicy"]).QwenPolicy()
        try:
            trainer = GRPOTrainer.from_config(env, policy, config, seed=seed, calibration=calibration, log_path=output_dir / f"{condition}_trace.csv", checkpoint_dir=output_dir / "checkpoints" / condition)
            trace=trainer.train(episodes, dry_run); write_results(output_dir / f"{condition}_results.csv", condition, trace, dry_run); results.append(trace)
        finally: env.close()
    return results
def main():
    p=argparse.ArgumentParser(); p.add_argument("--episodes",type=int,default=2); p.add_argument("--seed",type=int,default=0); p.add_argument("--dry-run",action="store_true"); a=p.parse_args(); run(a.episodes,a.seed,a.dry_run)
if __name__ == "__main__": main()
