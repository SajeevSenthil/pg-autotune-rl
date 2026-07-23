"""Canonical reward data structures shared by the environment and trainers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Measurements from one workload run; optional resources are percentages."""

    tps: float
    latency_avg: float
    latency_p95: float
    cpu_pct: float | None = None
    memory_pct: float | None = None
    disk_io: float | None = None
    success: bool = True
    error: str = ""

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "BenchmarkMetrics":
        def number(*names: str) -> float | None:
            for name in names:
                item = value.get(name)
                if item is not None:
                    return float(item)
            return None
        return cls(
            tps=float(number("tps") or 0.0),
            latency_avg=float(number("latency_avg", "avg_latency_ms", "average_latency_ms") or 0.0),
            latency_p95=float(number("latency_p95", "p95_latency_ms") or 0.0),
            cpu_pct=number("cpu_pct"), memory_pct=number("memory_pct", "mem_pct"),
            disk_io=number("disk_io"), success=bool(value.get("success", True)),
            error=str(value.get("error", "")),
        )


@dataclass(frozen=True)
class RawScore:
    score: float
    components: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RewardResult:
    reward: float
    raw_score: RawScore
    components: Mapping[str, float] = field(default_factory=dict)
    message: str = ""
