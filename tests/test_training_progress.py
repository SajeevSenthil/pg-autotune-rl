"""Console progress reporting for the training runner."""
from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts.run_training import _progress_reporter


class TrainingProgressTests(unittest.TestCase):
    def test_reports_all_stages_and_required_completion_details(self) -> None:
        output = io.StringIO()
        with patch("scripts.run_training.time.monotonic", side_effect=(10.0, 11.25)), redirect_stdout(output):
            report = _progress_reporter(10)
            report("starting", 0, {})
            report("generating", 0, {})
            report("evaluating", 0, {})
            report("updating", 0, {"action": {"type": "no_op"}, "raw_reward": .1, "calibrated_reward": .2})
            report("complete", 0, {"action": {"type": "no_op"}, "raw_reward": .1,
                                    "calibrated_reward": .2, "grpo_loss": .3})

        text = output.getvalue()
        self.assertIn("[Episode 1/10] Starting...", text)
        self.assertIn("Generating candidates...", text)
        self.assertIn("Evaluating candidates...", text)
        self.assertIn("Updating GRPO...", text)
        self.assertIn("[█░░░░░░░░░] 1/10", text)
        self.assertIn("action={'type': 'no_op'}", text)
        self.assertIn("raw reward=0.1", text)
        self.assertIn("calibrated reward=0.2", text)
        self.assertIn("GRPO loss=0.3", text)
        self.assertIn("elapsed=1.25s", text)


if __name__ == "__main__":
    unittest.main()
