"""Shared Hugging Face + LoRA backend for future trainable policy adapters.

This backend deliberately does not alter the Ollama inference adapters.  It provides
the differentiable local-model operations they will need when trainer optimization is
implemented.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .base_policy import _load_config


class LocalTrainablePolicyBackend:
    """Load a configured causal LM with a trainable LoRA adapter.

    The model architecture is inferred by ``AutoModelForCausalLM`` from
    ``hf_model_path``.  Consequently the same implementation supports both the Qwen
    and GLM configurations without backbone-specific code.
    """

    REQUIRED_CONFIG = (
        "hf_model_path",
        "lora_rank",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "adapter_output_dir",
    )

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)
        self.config = _load_config(self.config_path.read_text(encoding="utf-8"))
        self._validate_config(self.config)

        torch, AutoModelForCausalLM, AutoTokenizer, LoraConfig, TaskType, get_peft_model = self._dependencies()
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.config["hf_model_path"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.config["hf_model_path"],
            **self._model_loading_kwargs(),
        )
        self.gradient_checkpointing_enabled = self._enable_gradient_checkpointing(self.base_model)
        self.base_model.to("cuda" if torch.cuda.is_available() else "cpu")
        adapter_config = LoraConfig(
            r=int(self.config["lora_rank"]),
            lora_alpha=int(self.config["lora_alpha"]),
            lora_dropout=float(self.config["lora_dropout"]),
            target_modules=list(self.config["lora_target_modules"]),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(self.base_model, adapter_config)
        self.optimizer: Any | None = None
        self.scheduler: Any | None = None

    @staticmethod
    def _dependencies() -> tuple[Any, Any, Any, Any, Any, Any]:
        """Import optional training dependencies only when this backend is used."""
        try:
            import torch
            from peft import LoraConfig, TaskType, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install the training extras with `pip install -e .[train]` "
                "to use LocalTrainablePolicyBackend."
            ) from exc
        return torch, AutoModelForCausalLM, AutoTokenizer, LoraConfig, TaskType, get_peft_model

    @staticmethod
    def _model_loading_kwargs() -> Mapping[str, Any]:
        """Return the CPU-safe Hugging Face loading configuration.

        ``low_cpu_mem_usage`` uses Transformers' Accelerate-backed meta-device
        loading path: shard tensors are assigned directly to their final model
        parameters instead of coexisting with a fully initialized model.  It
        leaves the checkpoint dtype (BF16 for Qwen2.5-7B-Instruct) unchanged.
        """
        return {"torch_dtype": "auto", "low_cpu_mem_usage": True}

    @staticmethod
    def _enable_gradient_checkpointing(model: Any) -> bool:
        """Enable standard activation checkpointing when the model supports it."""
        enable = getattr(model, "gradient_checkpointing_enable", None)
        if not callable(enable):
            return False
        model.config.use_cache = False
        enable({"use_reentrant": False})
        require_inputs = getattr(model, "enable_input_require_grads", None)
        if callable(require_inputs):
            require_inputs()
        return True

    @classmethod
    def _validate_config(cls, config: Mapping[str, Any]) -> None:
        missing = [key for key in cls.REQUIRED_CONFIG if key not in config]
        if missing:
            raise ValueError(f"Missing trainable-policy configuration: {', '.join(missing)}")
        if int(config["lora_rank"]) < 1:
            raise ValueError("lora_rank must be positive")
        target_modules = config["lora_target_modules"]
        if not isinstance(target_modules, list) or not all(isinstance(item, str) for item in target_modules):
            raise ValueError("lora_target_modules must be a list of module names")

    @property
    def _device(self) -> Any:
        return next(self.model.parameters()).device

    def tokenize(self, prompt: str) -> Mapping[str, Any]:
        """Tokenize one prompt and move its tensors to the model device."""
        encoded = self.tokenizer(prompt, return_tensors="pt")
        return {name: value.to(self._device) for name, value in encoded.items()}

    def generate_action(self, prompt: str, *, max_new_tokens: int | None = None,
                        temperature: float | None = None) -> str:
        """Generate and return only completion text, matching ``BasePolicy._complete``."""
        inputs = self.tokenize(prompt)
        limit = int(max_new_tokens if max_new_tokens is not None else self.config.get("max_tokens", 256))
        sampling_temperature = float(temperature if temperature is not None else self.config.get("temperature", 0.2))
        self.eval()
        with self._torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=sampling_temperature > 0,
                temperature=sampling_temperature if sampling_temperature > 0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        prompt_tokens = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(generated[0, prompt_tokens:], skip_special_tokens=True)

    def generate_action_with_metadata(self, prompt: str, *, max_new_tokens: int | None = None,
                                      temperature: float | None = None) -> tuple[str, list[int], float]:
        """Sample one completion and retain the exact tokens and old log-probability."""
        inputs = self.tokenize(prompt)
        limit = int(max_new_tokens if max_new_tokens is not None else self.config.get("max_tokens", 256))
        sampling_temperature = float(temperature if temperature is not None else self.config.get("temperature", 0.2))
        generation_args = {"max_new_tokens": limit, "do_sample": sampling_temperature > 0,
                           "pad_token_id": self.tokenizer.pad_token_id}
        if sampling_temperature > 0:
            generation_args["temperature"] = sampling_temperature
        self.eval()
        with self._torch.no_grad():
            generated = self.model.generate(**inputs, **generation_args)
            prompt_tokens = inputs["input_ids"].shape[1]
            completion_ids = generated[0, prompt_tokens:]
            old_log_prob = float(self.compute_log_probs(prompt, completion_ids).sum().item())
        return self.tokenizer.decode(completion_ids, skip_special_tokens=True), completion_ids.tolist(), old_log_prob

    def candidate_log_probs(self, prompt: str, candidate_token_ids: Sequence[Sequence[int]], *, temperature: float) -> Any:
        """Return the model's normalized log policy over the finite safe action set."""
        if not candidate_token_ids:
            raise ValueError("candidate_token_ids must not be empty")
        scores = self._torch.stack([self.compute_log_probs(prompt, token_ids).sum() for token_ids in candidate_token_ids])
        return self._torch.log_softmax(scores / temperature, dim=0)

    def sample_candidate_action_with_metadata(self, prompt: str, valid_actions: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], str, list[int], float, list[list[int]], float]:
        """Sample one exact valid candidate from Qwen's normalized finite policy.

        This avoids free-text decoding and makes the behavior-policy probability used
        by GRPO match the trainable action distribution exactly.
        """
        actions = [dict(action) for action in valid_actions]
        if not actions:
            raise ValueError("valid_actions must not be empty")
        completions = [json.dumps(action, separators=(",", ":")) for action in actions]
        candidate_token_ids = [self.tokenizer(text, add_special_tokens=False)["input_ids"] for text in completions]
        temperature = max(float(self.config.get("temperature", 0.2)), 1e-6)
        self.eval()
        with self._torch.no_grad():
            log_probs = self.candidate_log_probs(prompt, candidate_token_ids, temperature=temperature)
            selected = int(self._torch.multinomial(log_probs.exp(), 1).item())
        return actions[selected], completions[selected], list(candidate_token_ids[selected]), float(log_probs[selected].item()), candidate_token_ids, temperature

    def compute_log_probs(self, prompt: str, completion: str | Sequence[int] | Any) -> Any:
        """Return differentiable log-probabilities for completion tokens.

        Element ``i`` is the log-probability assigned to the ``i``th completion token
        conditioned on the prompt and preceding completion tokens.  The returned torch
        tensor intentionally retains its gradient graph for a later policy update.
        """
        prompt_ids = self.tokenize(prompt)["input_ids"]
        if isinstance(completion, str):
            completion_ids = self.tokenizer(completion, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self._device)
        elif hasattr(completion, "dim"):
            completion_ids = completion.to(self._device)
            if completion_ids.dim() == 1:
                completion_ids = completion_ids.unsqueeze(0)
        else:
            completion_ids = self._torch.tensor(list(completion), device=self._device).unsqueeze(0)
        if completion_ids.numel() == 0:
            return self._torch.empty(0, device=self._device)

        input_ids = self._torch.cat((prompt_ids, completion_ids), dim=1)
        attention_mask = self._torch.ones_like(input_ids)
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        start = prompt_ids.shape[1] - 1
        token_logits = logits[:, start:start + completion_ids.shape[1], :]
        return self._torch.log_softmax(token_logits, dim=-1).gather(
            -1, completion_ids.unsqueeze(-1)
        ).squeeze(0).squeeze(-1)

    def train(self) -> None:
        """Put the LoRA-wrapped model into training mode."""
        self.model.train()

    def eval(self) -> None:
        """Put the LoRA-wrapped model into evaluation mode."""
        self.model.eval()

    def save_adapter(self, output_dir: str | Path | None = None) -> Path:
        """Persist adapter weights and tokenizer without writing base-model weights."""
        target = Path(output_dir or self.config["adapter_output_dir"])
        target.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(target)
        self.tokenizer.save_pretrained(target)
        return target

    def load_adapter(self, adapter_dir: str | Path | None = None) -> None:
        """Load adapter weights into the configured base model in trainable form."""
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("Install the training extras with `pip install -e .[train]`.") from exc
        self.model = PeftModel.from_pretrained(
            self.base_model, str(adapter_dir or self.config["adapter_output_dir"]), is_trainable=True
        )
        self.optimizer = None

    def set_scheduler(self, scheduler: Any | None) -> None:
        """Attach an optional scheduler; GRPO calls it after each optimizer step."""
        self.scheduler = scheduler

    def _optimizer_for(self, learning_rate: float) -> Any:
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError("The trainable backend has no adapter parameters")
        if self.optimizer is None:
            self.optimizer = self._torch.optim.AdamW(trainable, lr=learning_rate)
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
        return self.optimizer

    def optimizer_for(self, learning_rate: float) -> Any:
        """Return the LoRA-only optimizer for an external PPO update."""
        return self._optimizer_for(learning_rate)

    def update_grpo(self, samples: Sequence[Mapping[str, Any]], *, clip_epsilon: float,
                    learning_rate: float, max_grad_norm: float = 1.0) -> Mapping[str, float | bool | int]:
        """Apply one mean clipped-GRPO update to LoRA adapter parameters only."""
        if not samples:
            return {"loss": 0.0, "mean_ratio": 1.0, "grad_norm": 0.0}
        optimizer = self._optimizer_for(learning_rate)
        self.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        ratios = []
        for sample in samples:
            candidate_token_ids = sample.get("candidate_token_ids") or []
            if candidate_token_ids:
                selected = next((index for index, token_ids in enumerate(candidate_token_ids) if list(token_ids) == list(sample["token_ids"])), None)
                if selected is None:
                    raise ValueError("Selected token IDs were absent from the candidate set")
                new_log_prob = self.candidate_log_probs(
                    sample["prompt"], candidate_token_ids,
                    temperature=max(float(sample.get("sampling_temperature", 1.0)), 1e-6),
                )[selected]
            else:
                new_log_prob = self.compute_log_probs(sample["prompt"], sample["token_ids"]).sum()
            ratio = self._torch.exp(new_log_prob - float(sample["old_log_prob"]))
            advantage = self._torch.as_tensor(float(sample["advantage"]), device=ratio.device)
            unclipped = ratio * advantage
            clipped = self._torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantage
            objective = self._torch.minimum(unclipped, clipped)
            losses.append(-objective)
            ratios.append(ratio.detach())
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        before = [parameter.detach().clone() for parameter in trainable]
        # At the behavior policy the scalar mean loss can be zero because GRPO
        # advantages are centered.  Keeping this as a single tensor demonstrates
        # that its computational graph (and its gradient) are still intact.
        loss = self._torch.stack(losses).mean()
        loss_requires_grad = bool(loss.requires_grad)
        loss.backward()
        grad_norm = self._torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        nonzero_gradients = sum(
            int(parameter.grad is not None and bool(self._torch.count_nonzero(parameter.grad).item()))
            for parameter in trainable
        )
        optimizer.step()
        deltas = [parameter.detach() - old for parameter, old in zip(trainable, before)]
        changed = sum(int(bool(self._torch.count_nonzero(delta).item())) for delta in deltas)
        max_abs_delta = max((float(delta.abs().max().item()) for delta in deltas), default=0.0)
        delta_norm = float(self._torch.sqrt(sum(delta.float().square().sum() for delta in deltas)).item())
        if self.scheduler is not None:
            self.scheduler.step()
        return {"loss": float(loss.detach().item()), "loss_requires_grad": loss_requires_grad,
                "mean_ratio": float(self._torch.stack(ratios).mean().item()),
                "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
                "trainable_parameter_tensors": len(trainable), "nonzero_gradient_tensors": nonzero_gradients,
                "changed_parameter_tensors": changed, "max_abs_parameter_delta": max_abs_delta,
                "parameter_delta_norm": delta_norm}
