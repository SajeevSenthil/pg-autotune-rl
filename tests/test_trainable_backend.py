import unittest
from types import SimpleNamespace

from agent.policies.local_trainable_backend import LocalTrainablePolicyBackend


class TrainableBackendTests(unittest.TestCase):
    def test_model_loading_uses_transformers_low_cpu_memory_path(self):
        self.assertEqual(
            LocalTrainablePolicyBackend._model_loading_kwargs(),
            {"torch_dtype": "auto", "low_cpu_mem_usage": True},
        )

    def test_trainable_config_accepts_model_agnostic_lora_values(self):
        LocalTrainablePolicyBackend._validate_config({
            "hf_model_path": "organisation/model",
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "lora_target_modules": ["q_proj"],
            "adapter_output_dir": "checkpoints/adapter",
        })

    def test_trainable_config_requires_module_list_and_positive_rank(self):
        config = {
            "hf_model_path": "organisation/model", "lora_rank": 0,
            "lora_alpha": 16, "lora_dropout": 0.05,
            "lora_target_modules": "q_proj", "adapter_output_dir": "checkpoints/adapter",
        }
        with self.assertRaisesRegex(ValueError, "lora_rank"):
            LocalTrainablePolicyBackend._validate_config(config)

    def test_gradient_checkpointing_disables_cache_when_supported(self):
        class _Model:
            config = SimpleNamespace(use_cache=True)
            def gradient_checkpointing_enable(self, options): self.options = options
            def enable_input_require_grads(self): self.inputs_require_grads = True
        model = _Model()
        self.assertTrue(LocalTrainablePolicyBackend._enable_gradient_checkpointing(model))
        self.assertFalse(model.config.use_cache)
        self.assertEqual(model.options, {"use_reentrant": False})
        self.assertTrue(model.inputs_require_grads)
