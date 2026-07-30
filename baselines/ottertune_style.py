"""Simplified OtterTune-style similarity baseline, not Bayesian optimization.

This deliberately keeps a tiny workload-fingerprint-to-configuration repository and
uses cosine similarity over query-frequency vectors.  # TODO(plan): this is a
similarity-based stand-in, not a reproduction of OtterTune's full BO pipeline.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from envs.action_space import ActionSpace


_SPACE = re.compile(r"\s+")
_LITERAL = re.compile(r"(?:'[^']*'|\b\d+(?:\.\d+)?\b|:\w+|\$\d+)")

# The repository is intentionally small and hand-maintained for this baseline.
KNOWN_WORKLOADS: tuple[dict[str, Any], ...] = (
    {
        "fingerprint": {"select rental where return_date rental_date": 1.0},
        "configuration": {"type": "create_index", "table": "rental", "column": "return_date"},
    },
    {
        "fingerprint": {"select payment where payment_date": 1.0},
        "configuration": {"type": "create_index", "table": "payment", "column": "payment_date"},
    },
)


def _query_signature(query: str) -> str:
    """Compact a query into a stable query-frequency vector key."""
    normalized = _SPACE.sub(" ", _LITERAL.sub("?", query.lower())).strip()
    tables = re.findall(r"\b(?:from|join)\s+(\w+)", normalized)
    predicates = re.findall(r"\b(?:where|and|or)\s*\(?\s*(?:\w+\.)?(\w+)", normalized)
    if tables or predicates:
        return "select " + " ".join(tables[:1] + predicates)
    return normalized[:160]


def workload_fingerprint(state: Mapping[str, Any]) -> dict[str, float]:
    """Return a sparse vector keyed by normalized query signatures and weighted by calls."""
    vector: dict[str, float] = {}
    for statistic in state.get("query_statistics", []):
        signature = _query_signature(str(statistic.get("query", "")))
        vector[signature] = vector.get(signature, 0.0) + float(statistic.get("calls", 0) or 0)
    return vector


def cosine_similarity(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    dot = sum(value * right.get(key, 0.0) for key, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def nearest_configuration(state: Mapping[str, Any], repository: Sequence[Mapping[str, Any]] = KNOWN_WORKLOADS) -> dict[str, Any] | None:
    fingerprint = workload_fingerprint(state)
    if not fingerprint or not repository:
        return None
    nearest = max(repository, key=lambda item: cosine_similarity(fingerprint, item["fingerprint"]))
    return dict(nearest["configuration"])


def choose_action(state: Mapping[str, Any]) -> dict[str, Any]:
    """Recommend the nearest configuration only when it is currently valid."""
    recommendation = nearest_configuration(state)
    if recommendation and recommendation in ActionSpace().get_valid_actions(state):
        return recommendation
    return {"type": "no_op"}


def run(env: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
    state = env.reset()
    return env.step(choose_action(state))
