"""Typed in-memory rollout storage for PPO and GRPO."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
@dataclass(frozen=True)
class Transition:
    state: dict[str, Any]; action: dict[str, Any]; raw_reward: float; calibrated_reward: float; log_prob: float=0.0; group_id: int=0
class RolloutBuffer:
    def __init__(self) -> None: self.transitions: list[Transition]=[]
    def add(self, transition: Transition) -> None: self.transitions.append(transition)
    def groups(self) -> dict[int,list[Transition]]:
        result: dict[int,list[Transition]]={}
        for item in self.transitions: result.setdefault(item.group_id,[]).append(item)
        return result
    def clear(self) -> None: self.transitions.clear()
