"""DashScope adapter for Qwen chat completions."""
from __future__ import annotations
import os
from pathlib import Path
from .base_policy import BasePolicy

class QwenPolicy(BasePolicy):
    def __init__(self, config_path: str | Path="configs/models/qwen.yaml", **kwargs: object) -> None: super().__init__(config_path, **kwargs)
    def _complete(self, prompt: str) -> str:
        try: from dashscope import Generation
        except ImportError as exc: raise RuntimeError("Install dashscope to use QwenPolicy") from exc
        api_key=os.getenv(self.config.get("api_key_env", "DASHSCOPE_API_KEY"))
        if not api_key: raise RuntimeError("DASHSCOPE_API_KEY is required for Qwen inference")
        response=Generation.call(api_key=api_key,model=self.config["model"],messages=[{"role":"user","content":prompt}],temperature=self.config.get("temperature",0.2),max_tokens=self.config.get("max_tokens",256),result_format="message")
        if getattr(response,"status_code",200) != 200: raise RuntimeError(str(response))
        return response.output.choices[0].message.content
