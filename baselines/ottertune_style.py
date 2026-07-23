"""Simplified OtterTune-like nearest workload-frequency recommender."""
from typing import Any
def choose_action(state: dict[str,Any]) -> dict[str,Any]:
    # Explicit simplification: query-frequency signal chooses maintenance, not BO.
    return {"type":"analyze"} if state.get("query_statistics") else {"type":"no_op"}
