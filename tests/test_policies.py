import tempfile
import unittest
from pathlib import Path
from agent.policies.base_policy import BasePolicy
class _Policy(BasePolicy):
    def _complete(self,prompt): return '{"type":"no_op"}'
class PolicyTests(unittest.TestCase):
    def test_common_parser_returns_k_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            config=Path(directory)/"model.yaml"; config.write_text("{}")
            self.assertEqual(_Policy(config,log_dir=directory).propose_actions("state",3,[{"type":"no_op"}]),[{"type":"no_op"}]*3)
