"""High-level reward facade retaining component-level logging."""
from __future__ import annotations
from typing import Mapping
from .raw_score import RawScoreCalculator
from .types import BenchmarkMetrics, RewardResult

class RewardFunction:
    def __init__(self, weights: Mapping[str, float] | None = None, **legacy: float) -> None:
        self.calculator = RawScoreCalculator(weights, **legacy)
    def compute(self, baseline: BenchmarkMetrics, current: BenchmarkMetrics) -> RewardResult:
        score = self.calculator.compute(baseline, current)
        return RewardResult(score.score, score, score.components,
                            "Benchmark failed." if not current.success else "Reward computed successfully.")
