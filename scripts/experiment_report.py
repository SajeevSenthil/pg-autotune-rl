"""Build a self-contained GRPO report from already-written experiment artifacts."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Mapping


UPDATE_FIELDS = (
    ("loss", "loss"), ("loss.requires_grad", "loss_requires_grad"),
    ("mean_ratio", "mean_ratio"), ("grad_norm", "grad_norm"),
    ("trainable parameter tensor count", "trainable_parameter_tensors"),
    ("nonzero gradient tensor count", "nonzero_gradient_tensors"),
    ("changed parameter tensor count", "changed_parameter_tensors"),
    ("max absolute parameter delta", "max_abs_parameter_delta"),
    ("parameter delta L2 norm", "parameter_delta_norm"),
)


def write_experiment_report(output_dir: str | Path, *, model: str, episodes: int,
                            config: Mapping[str, Any], model_config: Mapping[str, Any],
                            started_at: str | None = None, ended_at: str | None = None,
                            duration_seconds: float | None = None) -> Path:
    """Render a report from CSV, diagnostics, and metadata; never evaluate or train."""
    root = Path(output_dir)
    results = _csv_rows(root / "results.csv")
    diagnostics = _diagnostics(root / "grpo_diagnostics.jsonl")
    by_episode = {int(item["episode"]): item for item in diagnostics if "episode" in item}
    metadata = _json(root / "metadata.json")
    report = root / "experiment_report.md"
    lines = ["# GRPO Experiment Report", "", "## 1. Experiment configuration", ""]
    pool_sizes = sorted({item.get("candidate_pool_size") for item in diagnostics if item.get("candidate_pool_size") is not None})
    configuration = {
        "Model": model, "Trainer": "grpo", "Episodes requested": episodes,
        "Group size": config.get("group_size"), "Learning rate": config.get("learning_rate"),
        "Reward calibration method": metadata.get("calibration", "river"),
        "Candidate pool size": _joined(pool_sizes), "Model/HF path": model_config.get("hf_model_path"),
        "LoRA configuration": _lora_config(model_config), "Random seed": config.get("seed"),
        "Output directory": str(root), "Experiment start time": started_at,
        "Experiment end time": ended_at, "Total duration": _duration(duration_seconds),
    }
    lines.extend(_key_values(configuration))
    lines.extend(["", "## 2. Overall results", "", "| Episode | Selected action | Selected raw reward | RiVER/calibrated reward | TPS | Average latency | p95 latency | GRPO loss | mean_ratio | grad_norm | parameter_delta_norm |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in results:
        diagnostic = by_episode.get(_integer(row.get("episode")), {})
        update = diagnostic.get("grpo_update", {})
        lines.append("| " + " | ".join((_value(row.get("episode")), _code(row.get("action")), _value(row.get("raw_reward")),
            _value(row.get("calibrated_reward")), _value(row.get("tps")), _value(row.get("avg_latency_ms")),
            _value(row.get("p95_latency_ms")), _value(update.get("loss")), _value(update.get("mean_ratio")),
            _value(update.get("grad_norm")), _value(update.get("parameter_delta_norm")))) + " |")
    if not results:
        lines.append("| not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded |")

    lines.extend(["", "## 3. Candidate-level diagnostics", ""])
    for diagnostic in diagnostics:
        episode = diagnostic.get("episode", "not recorded")
        selected = diagnostic.get("selected_candidate_index")
        lines.extend([f"### Episode {episode}", "", "| Index | Action JSON | Raw reward | RiVER/calibrated reward | Advantage | Reward components | Selected |", "|---:|---|---:|---:|---:|---|---|"])
        for candidate in diagnostic.get("candidates", []):
            lines.append(f"| {candidate.get('index', 'not recorded')} | {_code(json.dumps(candidate.get('action', {}), sort_keys=True))} | "
                         f"{_value(candidate.get('raw_reward'))} | {_value(candidate.get('calibrated_reward'))} | {_value(candidate.get('advantage'))} | "
                         f"{_code(json.dumps(candidate.get('reward_components', {}), sort_keys=True))} | {'yes' if candidate.get('index') == selected else 'no'} |")
        if not diagnostic.get("candidates"):
            lines.append("| not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded |")

    lines.extend(["", "## 4. GRPO update diagnostics", ""])
    for diagnostic in diagnostics:
        lines.extend([f"### Episode {diagnostic.get('episode', 'not recorded')}", "", "| Metric | Value |", "|---|---|"])
        update = diagnostic.get("grpo_update", {})
        lines.extend(f"| {label} | {_value(update.get(key))} |" for label, key in UPDATE_FIELDS)

    selected_types = Counter(_action_type(item.get("selected_action")) for item in diagnostics)
    lines.extend(["", "## 5. Action distribution", "", "### Per-episode sampled action types", ""])
    for diagnostic in diagnostics:
        lines.append(f"- Episode {diagnostic.get('episode', 'not recorded')}: {_distribution(diagnostic.get('sampled_action_type_distribution', {}))}")
    lines.extend(["", "### Cumulative sampled action types", "", _distribution(diagnostics[-1].get("cumulative_action_type_distribution", {}) if diagnostics else {}), "", "### Selected action types", "", _distribution(selected_types), ""])

    lines.extend(["## 6. Performance statistics", "", "| Metric | Value |", "|---|---|"])
    for label, field, operation in (("mean TPS", "tps", mean), ("minimum TPS", "tps", min), ("maximum TPS", "tps", max),
                                    ("mean average latency", "avg_latency_ms", mean), ("minimum latency", "avg_latency_ms", min), ("maximum latency", "avg_latency_ms", max),
                                    ("mean p95 latency", "p95_latency_ms", mean), ("minimum p95 latency", "p95_latency_ms", min), ("maximum p95 latency", "p95_latency_ms", max),
                                    ("mean raw reward", "raw_reward", mean), ("minimum raw reward", "raw_reward", min), ("maximum raw reward", "raw_reward", max),
                                    ("mean RiVER/calibrated reward", "calibrated_reward", mean)):
        values = _numbers(results, field)
        lines.append(f"| {label} | {_value(operation(values) if values else None)} |")

    updates = [item.get("grpo_update", {}) for item in diagnostics]
    nonzero_gradients = [u.get("nonzero_gradient_tensors") for u in updates if u.get("nonzero_gradient_tensors") is not None]
    changed = [u.get("changed_parameter_tensors") for u in updates if u.get("changed_parameter_tensors") is not None]
    deltas = [u.get("parameter_delta_norm") for u in updates if u.get("parameter_delta_norm") is not None]
    tied = [item.get("episode") for item in diagnostics if len({candidate.get("raw_reward") for candidate in item.get("candidates", [])}) == 1]
    log_evidence = any(row.get("log_probability") not in (None, "") for row in results)
    lines.extend(["", "## 7. Learning/update behavior", "",
                  f"- Nonzero gradients recorded: {_yes_no(nonzero_gradients, lambda value: value > 0)}.",
                  f"- LoRA parameters changed: {_yes_no(changed, lambda value: value > 0)}.",
                  f"- Changed parameter tensors: {_joined(changed)}.",
                  f"- Parameter delta L2 norms: {_joined(deltas)}.",
                  f"- Policy/log-probability evidence available: {'yes' if log_evidence else 'no'}.",
                  f"- Episodes with tied candidate raw rewards (zero ranking signal): {_joined(tied)}.",
                  "- This report does not claim learning beyond the recorded update evidence.", ""])

    missing = []
    if not diagnostics: missing.append("grpo_diagnostics.jsonl")
    if not results: missing.append("results.csv")
    lines.extend(["## 8. Errors and warnings", ""])
    lines.append("No recorded errors." if not missing else f"Missing diagnostics/output: {', '.join(missing)}.")
    checkpoint = root / "checkpoint" / "grpo_latest.json"
    produced = [path.name for path in (root / "results.csv", root / "trace.csv", root / "metadata.json", root / "grpo_diagnostics.jsonl", checkpoint) if path.exists()]
    produced.append(report.name)
    lines.extend(["", "## 9. Checkpoint/output verification", "", f"- Checkpoint created: {'yes' if checkpoint.is_file() else 'no'}.", f"- Checkpoint path: `{checkpoint}`.", f"- Diagnostics created: {'yes' if (root / 'grpo_diagnostics.jsonl').is_file() else 'no'}.", f"- Output files produced: {', '.join(f'`{name}`' for name in produced) or 'not recorded'}.", "", "## 10. Episode-by-episode interpretation", ""])
    for diagnostic in diagnostics:
        candidates = diagnostic.get("candidates", [])
        selected = diagnostic.get("selected_candidate_index")
        chosen = next((candidate for candidate in candidates if candidate.get("index") == selected), None)
        if chosen is None:
            lines.append(f"- Episode {diagnostic.get('episode', 'not recorded')}: selected action was not recorded.")
        else:
            highest = max((candidate.get("raw_reward") for candidate in candidates), default=None)
            comparison = "had the highest raw reward among the sampled candidates" if chosen.get("raw_reward") == highest else "was selected by calibrated reward ranking"
            lines.append(f"- Episode {diagnostic.get('episode')}: selected {_action_summary(chosen.get('action', {}))}, which {comparison}.")
    strongest = _extreme(results, "calibrated_reward", max); weakest = _extreme(results, "calibrated_reward", min)
    lines.extend(["", "## 11. Overall findings", "", f"- Strongest observed RiVER/calibrated reward: {_episode_value(strongest, 'calibrated_reward')}.", f"- Weakest observed RiVER/calibrated reward: {_episode_value(weakest, 'calibrated_reward')}.", f"- Selected-action distribution: {_distribution(selected_types)}.", f"- Reward behavior is reported from {len(results)} completed episode(s); no generalization or statistical-significance claim is made.", f"- Update behavior: nonzero gradients {_yes_no(nonzero_gradients, lambda value: value > 0)}; parameter changes {_yes_no(changed, lambda value: value > 0)}.", "", "## 12. Data quality / experiment limitations", "", f"- Only {len(results)} completed episode(s) are recorded; this is a small sample.", "- Benchmark/workload measurements may be noisy."])
    if tied: lines.append(f"- Tied candidate rewards occurred in episode(s) {_joined(tied)}, reducing ranking signal.")
    repeated = [item.get("episode") for item in diagnostics if len({json.dumps(c.get("action", {}), sort_keys=True) for c in item.get("candidates", [])}) < len(item.get("candidates", []))]
    if repeated: lines.append(f"- Repeated identical candidates occurred in episode(s) {_joined(repeated)}.")
    if len(selected_types) <= 1 and diagnostics: lines.append("- Selected actions are concentrated in one action type.")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file(): return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

def _diagnostics(path: Path) -> list[dict[str, Any]]:
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def _json(path: Path) -> Mapping[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

def _value(value: Any) -> str: return "not recorded" if value in (None, "") else str(value)
def _code(value: Any) -> str: return f"`{str(value).replace('`', '\\`')}`"
def _integer(value: Any) -> int: return int(value) if value not in (None, "") else -1
def _numbers(rows: list[Mapping[str, Any]], field: str) -> list[float]:
    values = []
    for row in rows:
        try: values.append(float(row[field]))
        except (KeyError, TypeError, ValueError): pass
    return values
def _joined(values: Any) -> str:
    values = list(values) if not isinstance(values, str) else [values]
    return ", ".join(map(str, values)) if values else "not recorded"
def _duration(value: float | None) -> str: return "not recorded" if value is None else f"{value:.2f} seconds"
def _key_values(values: Mapping[str, Any]) -> list[str]: return [f"- {key}: {_value(value)}" for key, value in values.items()]
def _lora_config(config: Mapping[str, Any]) -> str:
    values = {key: config[key] for key in ("lora_rank", "lora_alpha", "lora_dropout", "lora_target_modules") if key in config}
    return json.dumps(values, sort_keys=True) if values else "not recorded"
def _action_type(action: Any) -> str: return str(action.get("type", "not recorded")) if isinstance(action, Mapping) else "not recorded"
def _distribution(values: Mapping[str, Any]) -> str:
    total = sum(values.values()) if values else 0
    return ", ".join(f"{key}: {value} ({value / total:.1%})" for key, value in sorted(values.items())) if total else "not recorded"
def _yes_no(values: list[Any], predicate: Any) -> str: return "yes" if any(predicate(value) for value in values) else ("no" if values else "not recorded")
def _action_summary(action: Mapping[str, Any]) -> str:
    values = ", ".join(f"{key}={value}" for key, value in action.items() if key != "type")
    return f"{action.get('type', 'action')}({values})" if values else str(action.get("type", "action"))
def _extreme(rows: list[Mapping[str, Any]], field: str, operation: Any) -> Mapping[str, Any] | None:
    numbered = [(row, _numbers([row], field)) for row in rows]
    numbered = [(row, value[0]) for row, value in numbered if value]
    return operation(numbered, key=lambda pair: pair[1])[0] if numbered else None
def _episode_value(row: Mapping[str, Any] | None, field: str) -> str:
    return f"episode {row.get('episode')}: {_value(row.get(field))}" if row else "not recorded"
