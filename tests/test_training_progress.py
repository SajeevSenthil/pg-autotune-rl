"""Console progress reporting for the training runner."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.run_training import _progress_reporter, main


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

    def test_grpo_output_directory_creates_artifact_only_report(self) -> None:
        """The runner invokes reporting after writing artifacts, without a workload."""
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "grpo_10ep_diagnostic"
            base_env = SimpleNamespace(close=lambda: None)
            recording_env = SimpleNamespace(events=[], close=lambda: None)
            trainer = SimpleNamespace(train=lambda *args, **kwargs: [])

            def write_artifacts(destination, **kwargs):
                destination.mkdir(parents=True)
                (destination / "results.csv").write_text("episode,action,raw_reward,calibrated_reward,tps,avg_latency_ms,p95_latency_ms,log_probability\n", encoding="utf-8")
                (destination / "trace.csv").write_text("episode,action\n", encoding="utf-8")
                (destination / "grpo_diagnostics.jsonl").write_text("", encoding="utf-8")
                (destination / "metadata.json").write_text(json.dumps({"calibration": "river"}), encoding="utf-8")
                (destination / "checkpoint").mkdir()
                (destination / "checkpoint" / "grpo_latest.json").write_text("{}", encoding="utf-8")

            config = {"episodes": 10, "group_size": 4, "learning_rate": 0.001, "seed": 0}
            with patch.object(sys, "argv", ["run_training.py", "--model", "qwen", "--trainer", "grpo", "--output-dir", str(output_dir)]), \
                 patch("scripts.run_training._load_yaml", side_effect=[config, {}, {"hf_model_path": "test-model"}]), \
                 patch("scripts.run_training.PostgresEnv", return_value=base_env), \
                 patch("scripts.run_training.QwenPolicy", return_value=object()), \
                 patch("scripts.run_training.RecordingEnv", return_value=recording_env), \
                 patch("scripts.run_training.GRPOTrainer.from_config", return_value=trainer), \
                 patch("scripts.run_training.write_real_run", side_effect=write_artifacts):
                main()

            report = output_dir / "experiment_report.md"
            self.assertTrue(report.is_file())
            self.assertIn("# GRPO Experiment Report", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
