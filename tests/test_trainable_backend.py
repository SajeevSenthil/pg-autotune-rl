import unittest

from agent.policies.local_trainable_backend import LocalTrainablePolicyBackend


class TrainableBackendTests(unittest.TestCase):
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
