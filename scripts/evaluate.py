"""Evaluate one baseline against the real PostgreSQL environment."""
from __future__ import annotations

import argparse
import csv
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.postgres_env import PostgresEnv


RESULT_FIELDS = ("setup", "avg_latency_ms", "tps", "cpu_pct", "memory_pct", "raw_reward", "calibrated_reward")


def write_result(baseline: str, raw_reward: float, metrics: object, path: Path) -> None:
    """Append the common comparison schema consumed by later evaluation phases."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "setup": baseline,
            "avg_latency_ms": metrics.latency_avg,
            "tps": metrics.tps,
            "cpu_pct": metrics.cpu_pct,
            "memory_pct": metrics.memory_pct,
            "raw_reward": raw_reward,
            # Baselines do not form a candidate group, so no RiVER calibration applies.
            "calibrated_reward": raw_reward,
        })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", choices=("default_postgres", "rule_based", "ottertune_style"), required=True)
    args = parser.parse_args()
    env = PostgresEnv()
    try:
        _, raw_reward, _, info = importlib.import_module(f"baselines.{args.baseline}").run(env)
        write_result(args.baseline, raw_reward, info["metrics"], ROOT / "experiments" / "results.csv")
    finally:
        env.close()


if __name__ == "__main__":
    main()
