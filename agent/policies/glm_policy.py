"""Ollama adapter for local GLM completions."""
from __future__ import annotations
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .base_policy import BasePolicy


class GLMPolicy(BasePolicy):
    def __init__(self, config_path: str | Path="configs/models/glm.yaml", **kwargs: object) -> None:
        super().__init__(config_path, **kwargs)

    def _complete(self, prompt: str) -> str:
        """Request a non-streaming completion from the configured Ollama server."""
        payload = {
            "model": self.config["model"],
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.config["temperature"],
                "num_predict": self.config["max_tokens"],
            },
        }
        request = Request(
            self.config["endpoint"],
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.config["timeout"]) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama completion request failed: {exc}") from exc

        if body.get("error"):
            raise RuntimeError(f"Ollama completion request failed: {body['error']}")
        completion = body.get("response")
        if not isinstance(completion, str):
            raise RuntimeError("Ollama response did not contain a text completion")
        return completion
