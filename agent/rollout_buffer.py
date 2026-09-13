"""Typed in-memory rollout storage for PPO and GRPO."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
@dataclass(frozen=True)
class Transition:
    """One replay item; IDs preserve both episode and GRPO-group boundaries."""
    state: dict[str, Any]; action: dict[str, Any]; raw_reward: float; calibrated_reward: float; log_prob: float=0.0; group_id: int=0; episode_id: int=0; advantage: float=0.0; prompt: str=""; completion: str=""; token_ids: list[int]=field(default_factory=list); candidate_token_ids: list[list[int]]=field(default_factory=list); sampling_temperature: float=1.0
class RolloutBuffer:
    def __init__(self) -> None: self.transitions: list[Transition]=[]
    def add(self, transition: Transition) -> None: self.transitions.append(transition)
    def groups(self) -> dict[int,list[Transition]]:
        result: dict[int,list[Transition]]={}
        for item in self.transitions: result.setdefault(item.group_id,[]).append(item)
        return result
    def episodes(self) -> dict[int, list[Transition]]:
        result: dict[int, list[Transition]] = {}
        for item in self.transitions: result.setdefault(item.episode_id, []).append(item)
        return result
    def state_dict(self) -> dict[str, Any]:
        return {"transitions": [item.__dict__ for item in self.transitions]}
    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.transitions = [Transition(**item) for item in state.get("transitions", [])]
    def clear(self) -> None: self.transitions.clear()
