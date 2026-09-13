"""Common policy contract, prompt construction, validation, and parse logging."""
from __future__ import annotations
from abc import ABC, abstractmethod
import json
import logging
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from dataclasses import dataclass, field

from envs.action_space import ActionSpace

logger=logging.getLogger(__name__)
_JSON=re.compile(r"\{.*?\}", re.DOTALL)


@dataclass(frozen=True)
class TrainableActionSample:
    """Parsed action plus the exact completion metadata needed by GRPO."""
    action: dict[str, Any]
    prompt: str
    completion: str
    token_ids: list[int]
    old_log_prob: float
    candidate_token_ids: list[list[int]] = field(default_factory=list)
    sampling_temperature: float = 1.0


def _load_config(text: str) -> dict[str, Any]:
    """Load YAML when installed, with a tiny scalar-only fallback for model configs."""
    try:
        import yaml
        return yaml.safe_load(text) or {}
    except ImportError:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            result: dict[str, Any] = {}
            for line in text.splitlines():
                if ":" not in line or line.lstrip().startswith("#"):
                    continue
                key, value = (part.strip() for part in line.split(":", 1))
                result[key] = json.loads(value) if value[:1] in {'"', "[", "{"} else (float(value) if "." in value else int(value) if value.isdigit() else value)
            return result

class BasePolicy(ABC):
    def __init__(self, config_path: str | Path, *, action_space: ActionSpace | None=None, log_dir: str | Path | None=None) -> None:
        self.config_path=Path(config_path)
        text=self.config_path.read_text()
        self.config = _load_config(text)
        self.action_space=action_space or ActionSpace()
        self.log_dir=Path(log_dir or self.config.get("log_dir", "logs/policy")); self.log_dir.mkdir(parents=True,exist_ok=True)
        self.trainable_backend: Any | None = None
    @staticmethod
    def build_prompt(state_prompt: str, valid_actions: Sequence[Mapping[str, Any]]) -> str:
        return ("You are a PostgreSQL tuning policy. Choose exactly one safe action from the supplied candidates. "
                "Return only a JSON object using exactly the keys from one supplied candidate; the action name "
                "must use the key \"type\", never \"action\". Do not include Markdown or explanation.\n\n"+state_prompt+
                "\n\nValid candidates:\n"+json.dumps(list(valid_actions),separators=(",",":")))
    def _record_failure(self, raw: str, error: Exception | str) -> None:
        with (self.log_dir / "parse_failures.jsonl").open("a",encoding="utf-8") as handle:
            handle.write(json.dumps({"raw":raw,"error":str(error)})+"\n")
    def _parse_action(self, raw: str, valid_actions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        candidate_text=next(iter(_JSON.findall(raw)),raw)
        try:
            action=json.loads(candidate_text)
            # Qwen occasionally labels the action discriminator as ``action``.
            # Normalize only that unambiguous alias before schema and candidate checks.
            if isinstance(action, dict) and "type" not in action and isinstance(action.get("action"), str):
                action = {**action, "type": action["action"]}
                del action["action"]
            self.action_space.validate(action)
            # Candidate membership prevents a model from inventing potentially expensive SQL.
            if action not in valid_actions: raise ValueError("Action was not one of the supplied candidates")
            return action
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._record_failure(raw,exc); raise
    def propose_actions(self, state_prompt: str, k: int, valid_actions: Sequence[Mapping[str, Any]] | None=None) -> list[dict[str, Any]]:
        if k < 1: raise ValueError("k must be positive")
        candidates=list(valid_actions or [{"type":"no_op"}])
        actions=[]
        for sample_index in range(k):
            # Position bias otherwise makes a group of independent completions copy
            # the same candidate fragment.  The set itself is unchanged.
            ordered_candidates = candidates[sample_index % len(candidates):] + candidates[:sample_index % len(candidates)]
            prompt=self.build_prompt(state_prompt,ordered_candidates)
            try: actions.append(self._parse_action(self._complete(prompt),candidates))
            except Exception:
                try: actions.append(self._parse_action(self._complete(prompt+"\nRepair: output one valid candidate JSON only."),candidates))
                except Exception: actions.append({"type":"no_op"})
        return actions
    def enable_trainable_backend(self) -> Any:
        """Opt in to local Hugging Face training without changing Ollama inference."""
        if self.trainable_backend is None:
            from .local_trainable_backend import LocalTrainablePolicyBackend
            self.trainable_backend = LocalTrainablePolicyBackend(self.config_path)
        return self.trainable_backend
    def propose_training_samples(self, state_prompt: str, k: int, valid_actions: Sequence[Mapping[str, Any]] | None=None) -> list[TrainableActionSample]:
        """Sample trainable completions while preserving BasePolicy validation semantics."""
        if k < 1: raise ValueError("k must be positive")
        backend=self.enable_trainable_backend(); candidates=list(valid_actions or [{"type":"no_op"}])
        samples=[]
        for sample_index in range(k):
            ordered_candidates = candidates[sample_index % len(candidates):] + candidates[:sample_index % len(candidates)]
            prompt=self.build_prompt(state_prompt,ordered_candidates)
            finite_sampler = getattr(backend, "sample_candidate_action_with_metadata", None)
            if callable(finite_sampler):
                action, completion, token_ids, old_log_prob, candidate_token_ids, sampling_temperature = finite_sampler(prompt, candidates)
                samples.append(TrainableActionSample(action, prompt, completion, token_ids, float(old_log_prob), candidate_token_ids, float(sampling_temperature)))
                continue
            completion, token_ids, old_log_prob = backend.generate_action_with_metadata(prompt)
            try:
                action=self._parse_action(completion,candidates)
            except Exception:
                repair_prompt=prompt+"\nRepair: output one valid candidate JSON only."
                completion, token_ids, old_log_prob = backend.generate_action_with_metadata(repair_prompt)
                try:
                    action=self._parse_action(completion,candidates); prompt_for_sample=repair_prompt
                except Exception:
                    action={"type":"no_op"}; completion=json.dumps(action,separators=(",",":")); token_ids=[]; old_log_prob=0.0; prompt_for_sample=prompt
                samples.append(TrainableActionSample(action,prompt_for_sample,completion,token_ids,float(old_log_prob))); continue
            samples.append(TrainableActionSample(action,prompt,completion,token_ids,float(old_log_prob)))
        return samples
    @abstractmethod
    def _complete(self, prompt: str) -> str: """Request one completion from the configured provider."""
    def update(self, batch: Any) -> Mapping[str, float]:
        """Remote inference providers are not trainable in-place; subclasses may override."""
        raise NotImplementedError("This policy backend does not expose a local training update API")
