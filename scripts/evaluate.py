"""Evaluate a baseline against a real environment and append a CSV result."""
from __future__ import annotations
import argparse,csv,importlib
from pathlib import Path
from envs.postgres_env import PostgresEnv
def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--baseline",choices=("default_postgres","rule_based","ottertune_style"),required=True); args=p.parse_args(); env=PostgresEnv()
    try:
        state=env.reset(); action=importlib.import_module(f"baselines.{args.baseline}").choose_action(state); _,raw,_,info=env.step(action); metrics=info["metrics"]
        out=Path("experiments/results.csv"); new=not out.exists()
        with out.open("a",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=["setup","avg_latency_ms","tps","cpu_pct","memory_pct","raw_reward","calibrated_reward"])
            if new: writer.writeheader()
            writer.writerow({"setup":args.baseline,"avg_latency_ms":metrics.latency_avg,"tps":metrics.tps,"cpu_pct":metrics.cpu_pct,"memory_pct":metrics.memory_pct,"raw_reward":raw,"calibrated_reward":raw})
    finally: env.close()
if __name__=="__main__": main()
