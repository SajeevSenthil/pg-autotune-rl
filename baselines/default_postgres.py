"""Untuned PostgreSQL baseline."""
from typing import Any
def choose_action(state: dict[str,Any]) -> dict[str,Any]: return {"type":"no_op"}
