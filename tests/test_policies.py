import tempfile
import unittest
from pathlib import Path
from agent.policies.base_policy import BasePolicy
from agent.policies import GLMPolicy, QwenPolicy
class _Policy(BasePolicy):
    def _complete(self,prompt): return '{"type":"no_op"}'
class PolicyTests(unittest.TestCase):
    def test_common_parser_returns_k_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            config=Path(directory)/"model.yaml"; config.write_text("{}")
            self.assertEqual(_Policy(config,log_dir=directory).propose_actions("state",3,[{"type":"no_op"}]),[{"type":"no_op"}]*3)
    def test_provider_policies_share_validation_and_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            for policy_type, config_name in ((QwenPolicy, "qwen.yaml"), (GLMPolicy, "glm.yaml")):
                config = Path(directory) / config_name
                config.write_text("model: placeholder\napi_key_env: UNUSED\n")
                policy = policy_type(config, log_dir=directory)
                policy._complete = lambda prompt: "not JSON"  # type: ignore[method-assign]
                self.assertEqual(policy.propose_actions("structured state", 1, [{"type": "no_op"}]), [{"type": "no_op"}])
            self.assertTrue((Path(directory) / "parse_failures.jsonl").is_file())
