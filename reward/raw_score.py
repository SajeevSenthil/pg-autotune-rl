"""Normalized execution-score calculation for tuning actions."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from .types import BenchmarkMetrics, RawScore

DEFAULT_WEIGHTS = {"throughput": 0.5, "latency": 0.3, "p95_latency": 0.2,
                   "cpu": 0.0, "memory": 0.0, "disk_io": 0.0, "failure_penalty": 1.0}


def load_reward_weights(path: str | Path | None = None) -> dict[str, float]:
    """Load documented reward weights, falling back to stable project defaults.

    Missing configuration is deliberately non-fatal so reward utilities remain usable
    in lightweight unit tests and by callers embedding the environment elsewhere.
    """
    config_path = Path(path or Path(__file__).resolve().parents[1] / "configs" / "reward_weights.yaml")
    if not config_path.is_file():
        return dict(DEFAULT_WEIGHTS)
    try:
        import yaml
        configured = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (ImportError, OSError, ValueError):
        return dict(DEFAULT_WEIGHTS)
    return {**DEFAULT_WEIGHTS, **{str(key): float(value) for key, value in configured.items()}}


def _relative(before: float | None, after: float | None, higher_is_better: bool) -> float:
    """Percentage improvement, robust to unavailable or zero baselines."""
    if before is None or after is None or before <= 0:
        return 0.0
    return (after - before) / before if higher_is_better else (before - after) / before


class RawScoreCalculator:
    def __init__(self, weights: Mapping[str, float] | None = None, **legacy: float) -> None:
        weights = dict(weights or {})
        weights.update({"throughput": legacy["tps_weight"]} if "tps_weight" in legacy else {})
        weights.update({"latency": legacy["latency_weight"]} if "latency_weight" in legacy else {})
        weights.update({"p95_latency": legacy["p95_weight"]} if "p95_weight" in legacy else {})
        self.weights = {**load_reward_weights(), **weights}

    def compute(self, baseline: BenchmarkMetrics, current: BenchmarkMetrics) -> RawScore:
        if not current.success:
            penalty = float(self.weights["failure_penalty"])
            return RawScore(-penalty, {"failure_penalty": -penalty})
        improvements = {
            "throughput": _relative(baseline.tps, current.tps, True),
            "latency": _relative(baseline.latency_avg, current.latency_avg, False),
            "p95_latency": _relative(baseline.latency_p95, current.latency_p95, False),
            "cpu": _relative(baseline.cpu_pct, current.cpu_pct, False),
            "memory": _relative(baseline.memory_pct, current.memory_pct, False),
            "disk_io": _relative(baseline.disk_io, current.disk_io, False),
        }
        components = {name: self.weights[name] * value for name, value in improvements.items()}
        return RawScore(sum(components.values()), components)


def raw_score(before_metrics: Mapping[str, object] | BenchmarkMetrics,
              after_metrics: Mapping[str, object] | BenchmarkMetrics,
              weights: Mapping[str, float] | None = None) -> float:
    """Return the scalar score specified in the research formulation."""
    before = before_metrics if isinstance(before_metrics, BenchmarkMetrics) else BenchmarkMetrics.from_mapping(before_metrics)
    after = after_metrics if isinstance(after_metrics, BenchmarkMetrics) else BenchmarkMetrics.from_mapping(after_metrics)
    return RawScoreCalculator(weights).compute(before, after).score
