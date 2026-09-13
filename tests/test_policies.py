import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch
from agent.policies.base_policy import BasePolicy
from agent.policies import GLMPolicy, QwenPolicy
class _Policy(BasePolicy):
    def _complete(self,prompt): return '{"type":"no_op"}'
class PolicyTests(unittest.TestCase):
    def test_common_parser_returns_k_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            config=Path(directory)/"model.yaml"; config.write_text("{}")
            self.assertEqual(_Policy(config,log_dir=directory).propose_actions("state",3,[{"type":"no_op"}]),[{"type":"no_op"}]*3)

    def test_group_samples_rotate_candidate_order_without_expanding_it(self):
        class _RecordingPolicy(_Policy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs); self.prompts = []
            def _complete(self, prompt):
                self.prompts.append(prompt)
                return '{"type":"no_op"}'

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "model.yaml"; config.write_text("{}")
            policy = _RecordingPolicy(config, log_dir=directory)
            valid = [{"type":"no_op"}, {"type":"analyze", "table":"film"}]
            policy.propose_actions("state", 2, valid)
            self.assertLess(policy.prompts[0].find('{"type":"no_op"}'), policy.prompts[0].find('{"type":"analyze","table":"film"}'))
            self.assertLess(policy.prompts[1].find('{"type":"analyze","table":"film"}'), policy.prompts[1].find('{"type":"no_op"}'))

    def test_common_parser_normalizes_qwen_action_alias_before_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "model.yaml"; config.write_text("{}")
            policy = _Policy(config, log_dir=directory)
            self.assertEqual(
                policy._parse_action('{"action":"analyze","table":"actor"}', [{"type":"analyze","table":"actor"}]),
                {"type":"analyze","table":"actor"},
            )
            with self.assertRaises(ValueError):
                policy._parse_action('{"action":"repair","table":"actor"}', [{"type":"analyze","table":"actor"}])
    def test_provider_policies_share_validation_and_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            for policy_type, config_name in ((QwenPolicy, "qwen.yaml"), (GLMPolicy, "glm.yaml")):
                config = Path(directory) / config_name
                config.write_text("model: placeholder\napi_key_env: UNUSED\n")
                policy = policy_type(config, log_dir=directory)
                policy._complete = lambda prompt: "not JSON"  # type: ignore[method-assign]
                self.assertEqual(policy.propose_actions("structured state", 1, [{"type": "no_op"}]), [{"type": "no_op"}])
            self.assertTrue((Path(directory) / "parse_failures.jsonl").is_file())

    def test_qwen_policy_uses_ollama_generate_api(self):
        class _Response:
            def read(self):
                return b'{"response":"{\\\"type\\\":\\\"no_op\\\"}"}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "qwen.yaml"
            config.write_text("model: configured-qwen\nollama_url: http://localhost:11434/api/generate\n")
            policy = QwenPolicy(config, log_dir=directory)
            with patch("agent.policies.qwen_policy.urlopen", return_value=_Response()) as mocked_urlopen:
                self.assertEqual(policy._complete("choose an action"), '{"type":"no_op"}')

            request = mocked_urlopen.call_args.args[0]
            self.assertEqual(request.full_url, "http://localhost:11434/api/generate")
            self.assertEqual(mocked_urlopen.call_args.kwargs["timeout"], 120)
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(
                json.loads(request.data.decode("utf-8")),
                {
                    "model": "configured-qwen", "prompt": "choose an action", "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 256},
                },
            )

    def test_glm_policy_uses_configured_ollama_generate_api(self):
        class _Response:
            def read(self):
                return b'{"response":"completion"}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "glm.yaml"
            config.write_text(
                "endpoint: http://localhost:11434/api/generate\nmodel: configured-glm\n"
                "timeout: 31\ntemperature: 0.4\nmax_tokens: 99\n"
            )
            policy = GLMPolicy(config, log_dir=directory)
            with patch("agent.policies.glm_policy.urlopen", return_value=_Response()) as mocked_urlopen:
                self.assertEqual(policy._complete("choose an action"), "completion")

            request = mocked_urlopen.call_args.args[0]
            self.assertEqual(request.full_url, "http://localhost:11434/api/generate")
            self.assertEqual(mocked_urlopen.call_args.kwargs["timeout"], 31)
            self.assertEqual(
                json.loads(request.data.decode("utf-8")),
                {
                    "model": "configured-glm", "prompt": "choose an action", "stream": False,
                    "options": {"temperature": 0.4, "num_predict": 99},
                },
            )
