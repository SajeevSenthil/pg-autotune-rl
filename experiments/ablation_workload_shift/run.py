"""Run GRPO while switching the real workload at the halfway episode boundary."""
from __future__ import annotations
import argparse, sys
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT)) if str(ROOT) not in sys.path else None
from agent.grpo_trainer import GRPOTrainer
from experiments.ablation_utils import DryRunEnv,DryRunPolicy,load_yaml,seed_everything,write_results
from reward.river_calibration import calibrate_group
FIRST_WORKLOAD="lookup_customer_rentals.sql"; SECOND_WORKLOAD="overdue_payments.sql"
def condition_for_episode(episode:int, episodes:int)->str: return "pre_shift" if episode < episodes//2 else "post_shift"
def run(episodes=2, seed=0, dry_run=False, output_path:Path|None=None):
    output_path=output_path or ROOT/"experiments"/"ablation_workload_shift"/"results.csv"; seed_everything(seed); env=DryRunEnv() if dry_run else __import__("envs.postgres_env",fromlist=["PostgresEnv"]).PostgresEnv(); policy=DryRunPolicy() if dry_run else __import__("agent.policies",fromlist=["QwenPolicy"]).QwenPolicy(); config=load_yaml(ROOT/"configs/train_grpo.yaml")
    def select_workload(episode):
        if not dry_run: env.config=replace(env.config,workload=FIRST_WORKLOAD if condition_for_episode(episode,episodes)=="pre_shift" else SECOND_WORKLOAD)
    try:
        trace=GRPOTrainer.from_config(env,policy,config,seed=seed,calibration=calibrate_group,log_path=output_path.parent/"trace.csv",checkpoint_dir=output_path.parent/"checkpoints").train(episodes,dry_run,before_episode=select_workload)
        # Write per-episode labels without inventing measurements.
        output_path.parent.mkdir(parents=True,exist_ok=True)
        import csv
        from experiments.ablation_utils import RESULT_FIELDS
        with output_path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=RESULT_FIELDS); w.writeheader()
            for row in trace: w.writerow({"episode":row["episode"],"condition":f"{condition_for_episode(row['episode'],episodes)}{'_dry_run' if dry_run else ''}","avg_latency_ms":row.get("avg_latency_ms",0),"tps":row.get("tps",0),"cpu_pct":row.get("cpu_pct",0),"mem_pct":row.get("mem_pct",0),"raw_reward":row["raw_reward"],"calibrated_reward":row["calibrated_reward"]})
        return trace
    finally: env.close()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--episodes",type=int,default=2); p.add_argument("--seed",type=int,default=0); p.add_argument("--dry-run",action="store_true"); a=p.parse_args(); run(a.episodes,a.seed,a.dry_run)
if __name__=="__main__": main()
