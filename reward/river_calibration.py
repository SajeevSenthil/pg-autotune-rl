"""Rank-induced reward calibration used for GRPO candidate groups."""
from __future__ import annotations

from collections import deque
import math
from typing import Sequence


def calibrate_group(raw_scores: Sequence[float]) -> list[float]:
    """Map average tied ranks to evenly spaced values in [-1, 1].

    Ranking, unlike magnitude normalization, makes an extreme outlier no more dominant
    than the ordinal evidence supports.  Equal scores receive the same average rank.
    """
    scores = list(map(float, raw_scores))
    count = len(scores)
    if count == 0:
        return []
    if count == 1:
        return [0.0]
    sorted_indices = sorted(range(count), key=scores.__getitem__)
    ranks = [0.0] * count
    start = 0
    while start < count:
        end = start + 1
        while end < count and scores[sorted_indices[end]] == scores[sorted_indices[start]]:
            end += 1
        rank = (start + end - 1) / 2
        for position in range(start, end):
            ranks[sorted_indices[position]] = rank
        start = end
    return [2.0 * rank / (count - 1) - 1.0 for rank in ranks]


def calibrate_naive(raw_scores: Sequence[float]) -> list[float]:
    scores = list(map(float, raw_scores))
    if not scores:
        return []
    mean = sum(scores) / len(scores)
    variance = sum((score - mean) ** 2 for score in scores) / len(scores)
    std = math.sqrt(variance)
    return [0.0] * len(scores) if std == 0 else [(score - mean) / std for score in scores]


class RiverCalibration:
    """Compatibility helper for online diagnostics; GRPO uses group calibration."""
    def __init__(self, window_size: int = 100) -> None:
        self.history: deque[float] = deque(maxlen=window_size)
    def calibrate(self, raw_score: float) -> float:
        self.history.append(raw_score)
        return calibrate_group(self.history)[-1]
    def reset(self) -> None:
        self.history.clear()
