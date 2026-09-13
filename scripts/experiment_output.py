"""Real-run artifact writing without changing trainer learning behavior."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

RESULT_FIELDS = ("episode", "condition", "reward", "avg_latency_ms", "tps", "p95_latency_ms", "cpu_pct", "mem_pct", "disk_io", "raw_reward", "calibrated_reward")
TRACE_FIELDS = ("episode", "action", "raw_reward", "calibrated_reward", "log_probability", "tps", "avg_latency_ms", "p95_latency_ms", "cpu_pct", "mem_pct", "disk_io")


class RecordingEnv:
    """Record only the real ``step`` observations already returned by an environment."""
    def __init__(self, env: Any) -> None:
        self.env, self.events = env, []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def step(self, action: Mapping[str, Any]) -> Any:
        result = self.env.step(action)
        info = result[3] if len(result) > 3 else {}
        self.events.append({"action": dict(action), "reward": result[1], "metrics": info.get("metrics")})
        return result


def write_real_run(output_dir: str | Path, *, model: str, trainer_name: str, episodes: int,
                   config: Mapping[str, Any], environment: Any, trainer: Any, events: list[dict[str, Any]],
                   trainer_rows: list[Any] | None = None) -> dict[str, Path]:
    """Write isolated results, trace, and metadata from facts captured in a real run."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    condition = "river" if trainer_name == "grpo" else "ppo"
    transitions = list(getattr(getattr(trainer, "buffer", None), "transitions", []))
    rows = _rows(trainer_name, transitions, events, trainer_rows or [])
    results = destination / "results.csv"; trace = destination / "trace.csv"; metadata = destination / "metadata.json"
    _write_csv(results, RESULT_FIELDS, rows)
    _write_csv(trace, TRACE_FIELDS, rows)
    env_config = environment.config
    known = {
        "model": model, "backbone": model, "trainer": trainer_name,
        "seed": config.get("seed"), "episode_count": episodes, "workload": env_config.workload,
        "postgresql_configuration": f"{env_config.container_name}@{env_config.host}:{env_config.port}/{env_config.database}",
        "learning_rate": config.get("learning_rate"), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(destination / "checkpoint"), "run_id": destination.name,
    }
    if trainer_name == "grpo":
        known["calibration"] = "river"
    metadata.write_text(json.dumps({key: value for key, value in known.items() if value is not None}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"results": results, "trace": trace, "metadata": metadata, "checkpoint": destination / "checkpoint"}


def _rows(trainer_name: str, transitions: list[Any], events: list[dict[str, Any]], trainer_rows: list[Any]) -> list[dict[str, Any]]:
    # One real event is emitted per episode. GRPO stores a group; retain the actually
    # executed action by matching the selected reward/calibration pair when possible.
    output: list[dict[str, Any]] = []
    grouped: dict[int, list[Any]] = {}
    for item in transitions:
        grouped.setdefault(int(item.episode_id), []).append(item)
    for episode, event in enumerate(events):
        candidates = grouped.get(episode, [])
        matches = [item for item in candidates if dict(item.action) == event["action"]]
        chosen = matches[0] if len(matches) == 1 else None
        metrics = event.get("metrics")
        metric = lambda name: getattr(metrics, name, None) if metrics is not None else None
        trainer_row = trainer_rows[episode] if episode < len(trainer_rows) and isinstance(trainer_rows[episode], Mapping) else {}
        raw = trainer_row.get("raw_reward", getattr(chosen, "raw_reward", event.get("reward")))
        calibrated = trainer_row.get("calibrated_reward", getattr(chosen, "calibrated_reward", raw))
        output.append({"episode": episode, "condition": "river" if trainer_name == "grpo" else "ppo",
                       "action": json.dumps(event["action"], sort_keys=True), "raw_reward": raw,
                       "calibrated_reward": calibrated, "reward": calibrated, "log_probability": getattr(chosen, "log_prob", None),
                       "tps": metric("tps"), "avg_latency_ms": metric("latency_avg"), "p95_latency_ms": metric("latency_p95"),
                       "cpu_pct": metric("cpu_pct"), "mem_pct": metric("memory_pct"), "disk_io": metric("disk_io")})
    return output


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore"); writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})
