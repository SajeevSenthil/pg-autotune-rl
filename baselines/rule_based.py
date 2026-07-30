"""A deliberately small query-statistics index heuristic baseline."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from envs.action_space import ActionSpace


MIN_QUERY_CALLS = 10
_PREDICATE = re.compile(r"\b(?:where|and|or)\s*\(?\s*(?:(\w+)\.)?(\w+)\b", re.IGNORECASE)
_TABLE_ALIAS = re.compile(r"\b(?:from|join)\s+(\w+)(?:\s+(?:as\s+)?(\w+))?", re.IGNORECASE)


def _filtered_columns(query: str) -> list[tuple[str | None, str]]:
    """Extract simple WHERE/AND predicate references; this is not a SQL parser."""
    aliases = {
        alias.lower(): table.lower()
        for table, alias in _TABLE_ALIAS.findall(query)
        if alias and alias.lower() not in {"where", "on", "join"}
    }
    return [(aliases.get(alias.lower()) if alias else None, column.lower())
            for alias, column in _PREDICATE.findall(query)]


def choose_action(state: Mapping[str, Any], *, min_query_calls: int = MIN_QUERY_CALLS) -> dict[str, Any]:
    """Create one valid index for the most frequently filtered unindexed column.

    Candidate generation and catalog validation remain owned by ``ActionSpace`` so the
    heuristic cannot bypass the environment's safety rules.
    """
    valid_actions = ActionSpace().get_valid_actions(state)
    valid_indexes = {
        (str(action["table"]), str(action["column"])): action
        for action in valid_actions if action.get("type") == "create_index"
    }
    scores: dict[tuple[str, str], int] = {}
    for statistic in state.get("query_statistics", []):
        calls = int(statistic.get("calls", 0) or 0)
        if calls < min_query_calls:
            continue
        for table, column in _filtered_columns(str(statistic.get("query", ""))):
            for candidate_table, candidate_column in valid_indexes:
                if candidate_column == column and (table is None or table == candidate_table):
                    scores[(candidate_table, candidate_column)] = scores.get((candidate_table, candidate_column), 0) + calls
    if scores:
        best = max(scores, key=scores.get)
        return dict(valid_indexes[best])
    return {"type": "no_op"}


def run(env: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
    state = env.reset()
    return env.step(choose_action(state))
