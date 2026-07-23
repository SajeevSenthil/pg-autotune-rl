"""ZhipuAI adapter for GLM chat completions."""
from __future__ import annotations
import os
from pathlib import Path
from .base_policy import BasePolicy

class GLMPolicy(BasePolicy):
    def __init__(self, config_path: str | Path="configs/models/glm.yaml", **kwargs: object) -> None: super().__init__(config_path, **kwargs)
    def _complete(self, prompt: str) -> str:
        try: from zhipuai import ZhipuAI
        except ImportError as exc: raise RuntimeError("Install zhipuai to use GLMPolicy") from exc
        key=os.getenv(self.config.get("api_key_env", "ZHIPUAI_API_KEY"))
        if not key: raise RuntimeError("ZHIPUAI_API_KEY is required for GLM inference")
        client=ZhipuAI(api_key=key); response=client.chat.completions.create(model=self.config["model"],messages=[{"role":"user","content":prompt}],temperature=self.config.get("temperature",0.2),max_tokens=self.config.get("max_tokens",256))
        return response.choices[0].message.content
