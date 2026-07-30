"""Common policy contract, prompt construction, validation, and parse logging."""
from __future__ import annotations
from abc import ABC, abstractmethod
import json
import logging
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from envs.action_space import ActionSpace

logger=logging.getLogger(__name__)
_JSON=re.compile(r"\{.*?\}", re.DOTALL)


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
    @staticmethod
    def build_prompt(state_prompt: str, valid_actions: Sequence[Mapping[str, Any]]) -> str:
        return ("You are a PostgreSQL tuning policy. Choose exactly one safe action from the supplied candidates. "
                "Return only a JSON object; do not include Markdown or explanation.\n\n"+state_prompt+
                "\n\nValid candidates:\n"+json.dumps(list(valid_actions),separators=(",",":")))
    def _record_failure(self, raw: str, error: Exception | str) -> None:
        with (self.log_dir / "parse_failures.jsonl").open("a",encoding="utf-8") as handle:
            handle.write(json.dumps({"raw":raw,"error":str(error)})+"\n")
    def _parse_action(self, raw: str, valid_actions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        candidate_text=next(iter(_JSON.findall(raw)),raw)
        try:
            action=json.loads(candidate_text); self.action_space.validate(action)
            # Candidate membership prevents a model from inventing potentially expensive SQL.
            if action not in valid_actions: raise ValueError("Action was not one of the supplied candidates")
            return action
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._record_failure(raw,exc); raise
    def propose_actions(self, state_prompt: str, k: int, valid_actions: Sequence[Mapping[str, Any]] | None=None) -> list[dict[str, Any]]:
        if k < 1: raise ValueError("k must be positive")
        candidates=list(valid_actions or [{"type":"no_op"}])
        prompt=self.build_prompt(state_prompt,candidates); actions=[]
        for _ in range(k):
            try: actions.append(self._parse_action(self._complete(prompt),candidates))
            except Exception:
                try: actions.append(self._parse_action(self._complete(prompt+"\nRepair: output one valid candidate JSON only."),candidates))
                except Exception: actions.append({"type":"no_op"})
        return actions
    @abstractmethod
    def _complete(self, prompt: str) -> str: """Request one completion from the configured provider."""
    def update(self, batch: Any) -> Mapping[str, float]:
        """Remote inference providers are not trainable in-place; subclasses may override."""
        raise NotImplementedError("This policy backend does not expose a local training update API")
