"""GRPO orchestration: candidate evaluation, rank calibration, trace persistence."""
from __future__ import annotations
import csv
from pathlib import Path
from typing import Any
from reward.river_calibration import calibrate_group
from .rollout_buffer import RolloutBuffer, Transition
from envs.state_builder import state_to_prompt

class GRPOTrainer:
    def __init__(self, env: Any, policy: Any, group_size: int=4, log_path: str | Path="reward_trace.csv") -> None:
        self.env,self.policy,self.group_size=env,policy,group_size; self.buffer=RolloutBuffer(); self.log_path=Path(log_path)
    def train(self, episodes: int, dry_run: bool=False) -> list[dict[str, Any]]:
        trace=[]
        for episode in range(episodes):
            state=self.env.reset(); candidates=self.env.action_space_engine.get_valid_actions(state)
            actions=self.policy.propose_actions(state_to_prompt(state),self.group_size,candidates)
            # Snapshot isolation means each action must be independently reset for honest scoring.
            scores=[]; outcomes=[]
            for action in actions:
                state=self.env.reset(); _, raw, _, info=self.env.step(action); scores.append(raw); outcomes.append((state,action,info))
            calibrated=calibrate_group(scores); chosen=max(range(len(scores)),key=scores.__getitem__)
            for index,(state,action,info) in enumerate(outcomes): self.buffer.add(Transition(state,action,scores[index],calibrated[index],group_id=episode))
            metrics=outcomes[chosen][2]["metrics"]; row={"episode":episode,"raw_reward":scores[chosen],"calibrated_reward":calibrated[chosen],"tps":metrics.tps,"avg_latency_ms":metrics.latency_avg}
            trace.append(row)
        self._write_trace(trace); return trace
    def _write_trace(self, rows: list[dict[str,Any]]) -> None:
        self.log_path.parent.mkdir(parents=True,exist_ok=True)
        with self.log_path.open("w",newline="",encoding="utf-8") as out:
            writer=csv.DictWriter(out,fieldnames=["episode","raw_reward","calibrated_reward","tps","avg_latency_ms"]); writer.writeheader(); writer.writerows(rows)
