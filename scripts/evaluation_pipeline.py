"""Fail-closed discovery and aggregation of real RiVER-DB experiment results."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

REJECTED_MARKERS = (
    "_dry_run", "dry_run", "dry-run", "dry run", "dryrun", "dryrunenv",
    "dryrunpolicy", "synthetic", "mock", "placeholder", "exploratory", "fake",
)
METRIC_COLUMNS = ("avg_latency_ms", "tps", "p95_latency_ms", "raw_reward", "calibrated_reward")
EXPECTED_METHODS = (
    "Default PostgreSQL", "Rule-based indexing", "Simplified OtterTune-style baseline",
    "Qwen + RiVER", "Qwen + Naive calibration", "GLM + RiVER", "GLM + Naive calibration",
)


class EvaluationDataError(RuntimeError):
    """Raised when a purported experiment result is not research-report eligible."""


@dataclass(frozen=True)
class ResultFile:
    path: Path
    rows: list[dict[str, str]]
    metadata: dict[str, Any]


def _has_marker(value: str) -> bool:
    return any(marker in value.casefold() for marker in REJECTED_MARKERS)


def rejection_reason(path: Path) -> str | None:
    """Validate one CSV and return its ineligibility reason, without guessing data."""
    if _has_marker(str(path).replace("\\", "/")):
        return "path/name contains an exploratory-data marker"
    if "trace" in path.stem.casefold():
        return "unprovenanced trainer trace"
    if "result" not in path.stem.casefold():
        return "not a named experiment result CSV"
    try:
        text = path.read_text(encoding="utf-8")
        if _has_marker(text):
            return "CSV content contains an exploratory-data marker"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return f"invalid CSV: {exc}"
    if not rows:
        return "contains no result rows"
    fields = set(rows[0])
    if not {"avg_latency_ms", "tps", "raw_reward", "calibrated_reward"}.issubset(fields):
        return "missing required experiment-result columns"
    for number, row in enumerate(rows, 2):
        if _has_marker(" ".join(value or "" for value in row.values())):
            return f"row {number} contains an exploratory-data marker"
        for metric in METRIC_COLUMNS:
            value = row.get(metric, "")
            if value and (not _is_number(value)):
                return f"row {number} has a non-numeric {metric}"
    return None


def _is_number(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def discover_real_results(root: str | Path) -> tuple[list[ResultFile], list[tuple[Path, str]]]:
    """Return validated real files and every excluded file, never mixing the two."""
    base = Path(root)
    accepted: list[ResultFile] = []
    rejected: list[tuple[Path, str]] = []
    for path in sorted(base.rglob("*.csv")) if base.is_dir() else []:
        reason = rejection_reason(path)
        if reason:
            rejected.append((path, reason))
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        metadata_path = path.parent / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            rejected.append((path, "invalid metadata.json")); continue
        accepted.append(ResultFile(path, rows, metadata))
    return accepted, rejected


def _number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    return float(value) if value and _is_number(value) else None


def _last_row(rows: list[dict[str, str]]) -> dict[str, str]:
    """Use the final episode when available; otherwise retain the recorded row."""
    if rows and "episode" in rows[0]:
        return max(rows, key=lambda item: _number(item, "episode") if _number(item, "episode") is not None else -1)
    return rows[-1]


def classify_results(files: list[ResultFile]) -> dict[str, dict[str, Any]]:
    """Map only unambiguous real result files to plan.md comparison methods."""
    methods: dict[str, dict[str, Any]] = {}
    baseline_names = {
        "default_postgres": "Default PostgreSQL", "rule_based": "Rule-based indexing",
        "ottertune_style": "Simplified OtterTune-style baseline",
    }
    for item in files:
        relative = item.path.as_posix().casefold()
        for row in item.rows:
            setup = row.get("setup", "")
            if setup in baseline_names:
                methods[baseline_names[setup]] = _record(item.path, row, setup, item.metadata)
        if "ablation_reward_calibration" in relative:
            condition = row_condition(item.rows)
            last = _last_row(item.rows)
            backbone = (last.get("model") or last.get("backbone") or "qwen").casefold()
            if condition == "river":
                methods[f"{'GLM' if backbone == 'glm' else 'Qwen'} + RiVER"] = _record(item.path, last, condition, item.metadata)
            elif condition == "naive":
                methods[f"{'GLM' if backbone == 'glm' else 'Qwen'} + Naive calibration"] = _record(item.path, last, condition, item.metadata)
        if "ablation_llm_backbone" in relative:
            condition = row_condition(item.rows)
            if condition == "qwen": methods["Qwen + RiVER"] = _record(item.path, _last_row(item.rows), condition, item.metadata)
            if condition == "glm": methods["GLM + RiVER"] = _record(item.path, _last_row(item.rows), condition, item.metadata)
        if item.metadata.get("trainer") == "grpo" and item.metadata.get("calibration") == "river":
            model = str(item.metadata.get("model") or item.metadata.get("backbone") or "").casefold()
            if model in {"qwen", "glm"}:
                methods[f"{'Qwen' if model == 'qwen' else 'GLM'} + RiVER"] = _record(item.path, _last_row(item.rows), row_condition(item.rows), item.metadata)
    return methods


def row_condition(rows: list[dict[str, str]]) -> str:
    values = {row.get("condition", "").casefold() for row in rows}
    return values.pop() if len(values) == 1 else ""


def _record(path: Path, row: dict[str, str], condition: str, file_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    metadata = dict(file_metadata or {})
    metadata.update({key: row[key] for key in ("model", "backbone", "calibration", "trainer", "training_algorithm", "workload", "seed", "episode", "checkpoint", "run_id") if row.get(key, "")})
    return {"status": "REAL", "source": str(path), "condition": condition, "metadata": metadata,
            "reward": _number(row, "calibrated_reward") if _number(row, "calibrated_reward") is not None else _number(row, "raw_reward"),
            "tps": _number(row, "tps"), "avg_latency_ms": _number(row, "avg_latency_ms"),
            "cpu_pct": _number(row, "cpu_pct"), "memory_pct": _number(row, "memory_pct") if _number(row, "memory_pct") is not None else _number(row, "mem_pct"),
            "p95_latency_ms": _number(row, "p95_latency_ms")}


def comparison_rows(methods: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"method": method, **(methods.get(method) or {"status": "MISSING", "source": "", "condition": "", "metadata": {}, "reward": None, "tps": None, "avg_latency_ms": None, "cpu_pct": None, "memory_pct": None, "p95_latency_ms": None})} for method in EXPECTED_METHODS]
