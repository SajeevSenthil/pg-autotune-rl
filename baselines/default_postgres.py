"""Untuned PostgreSQL baseline that measures an untouched restored snapshot."""

from __future__ import annotations

from typing import Any


def choose_action(state: dict[str, Any]) -> dict[str, Any]:
    """Return the only action allowed by this baseline: do nothing."""
    del state
    return {"type": "no_op"}


def run(env: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
    """Restore via ``env.reset`` and benchmark without making a tuning change."""
    state = env.reset()
    return env.step(choose_action(state))
