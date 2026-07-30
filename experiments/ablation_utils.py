"""Shared, lightweight utilities for Phase 6 ablation runners."""
from __future__ import annotations
import csv
import random
from pathlib import Path
from typing import Any

RESULT_FIELDS = ("episode", "condition", "avg_latency_ms", "tps", "cpu_pct", "mem_pct", "raw_reward", "calibrated_reward")

class DryRunEnv:
    def __init__(self) -> None:
        from envs.action_space import ActionSpace
        self.action_space_engine = ActionSpace(); self.config = None
    def reset(self):
        return {"table_statistics": [{"table": "rental"}], "indexes": [], "query_statistics": [], "index_candidates": [{"table": "rental", "column": "return_date"}]}
    def close(self): pass

class DryRunPolicy:
    def propose_actions(self, state_prompt, k, valid_actions): return [dict(valid_actions[i % len(valid_actions)]) for i in range(k)]
    def update(self, batch): return {"dry_run": 1.0}

def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np; np.random.seed(seed)
    except ImportError: pass

def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        values = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" not in line or line.lstrip().startswith("#"): continue
            key, value = (item.strip() for item in line.split(":", 1))
            try: values[key] = int(value)
            except ValueError:
                try: values[key] = float(value)
                except ValueError: values[key] = value
        return values

def write_results(path: Path, condition: str, trace: list[dict[str, Any]], dry_run: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    label = f"{condition}_dry_run" if dry_run else condition
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS); writer.writeheader()
        for row in trace:
            writer.writerow({"episode": row["episode"], "condition": label, "avg_latency_ms": row.get("avg_latency_ms", 0.0), "tps": row.get("tps", 0.0), "cpu_pct": row.get("cpu_pct", 0.0), "mem_pct": row.get("mem_pct", 0.0), "raw_reward": row["raw_reward"], "calibrated_reward": row["calibrated_reward"]})
