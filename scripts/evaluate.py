"""Build plan.md's final comparison tables from real experiment outputs only."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.evaluation_pipeline import EXPECTED_METHODS, classify_results, comparison_rows, discover_real_results

TABLE_FIELDS = ("method", "status", "reward", "tps", "avg_latency_ms", "p95_latency_ms", "cpu_pct", "memory_pct", "source", "condition", "metadata")
RESULT_FIELDS = ("setup", "avg_latency_ms", "tps", "cpu_pct", "memory_pct", "raw_reward", "calibrated_reward")


def write_result(baseline: str, raw_reward: float, metrics: object, path: Path) -> None:
    """Append a real baseline measurement in the common experiment-result schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({"setup": baseline, "avg_latency_ms": metrics.latency_avg, "tps": metrics.tps,
                         "cpu_pct": metrics.cpu_pct, "memory_pct": metrics.memory_pct,
                         "raw_reward": raw_reward, "calibrated_reward": raw_reward})


def build_evaluation(experiments_root: str | Path = "experiments", output_dir: str | Path | None = None) -> dict[str, Path]:
    root = Path(experiments_root); destination = Path(output_dir) if output_dir else root / "evaluation"
    files, rejected = discover_real_results(root); methods = classify_results(files); rows = comparison_rows(methods)
    destination.mkdir(parents=True, exist_ok=True)
    table = destination / "final_method_comparison.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS); writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], sort_keys=True) if key == "metadata" else row.get(key, "") for key in TABLE_FIELDS})
    missing = destination / "missing_experiments.md"
    absent = [row["method"] for row in rows if row.get("status") == "MISSING"]
    lines = ["# Evaluation availability", "", "## Missing expected methods", ""]
    lines += [f"- {item}" for item in absent] or ["- None"]
    lines += ["", "## Rejected inputs (not mixed with real results)", ""]
    lines += [f"- `{path}`: {reason}" for path, reason in rejected] or ["- None"]
    lines += ["", "P95 latency is reported only when an eligible source CSV supplies `p95_latency_ms`; no value is inferred."]
    missing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"table": table, "availability": missing}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--experiments-root", default="experiments"); parser.add_argument("--output-dir")
    parser.add_argument("--baseline", choices=("default_postgres", "rule_based", "ottertune_style"))
    args = parser.parse_args()
    if args.baseline:
        from envs.postgres_env import PostgresEnv
        env = PostgresEnv()
        try:
            _, reward, _, info = importlib.import_module(f"baselines.{args.baseline}").run(env)
            write_result(args.baseline, reward, info["metrics"], ROOT / args.experiments_root / "results.csv")
        finally:
            env.close()
        return
    outputs = build_evaluation(args.experiments_root, args.output_dir)
    print("Evaluation outputs:", *(str(path) for path in outputs.values()), sep="\n")


if __name__ == "__main__": main()
