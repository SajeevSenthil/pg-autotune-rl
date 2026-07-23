"""Small single-trajectory PPO-compatible collection loop."""
from __future__ import annotations
from typing import Any
from envs.state_builder import state_to_prompt
from .rollout_buffer import RolloutBuffer, Transition
class PPOTrainer:
    def __init__(self, env: Any, policy: Any, clip_epsilon: float=.2) -> None: self.env,self.policy,self.clip_epsilon=env,policy,clip_epsilon; self.buffer=RolloutBuffer()
    def train(self, episodes: int) -> list[float]:
        rewards=[]
        for episode in range(episodes):
            state=self.env.reset(); valid=self.env.action_space_engine.get_valid_actions(state); action=self.policy.propose_actions(state_to_prompt(state),1,valid)[0]
            _,reward,_,_=self.env.step(action); self.buffer.add(Transition(state,action,reward,reward,group_id=episode)); rewards.append(reward)
        return rewards
