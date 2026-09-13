"""Tests for the artifact-only GRPO experiment report."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.experiment_report import write_experiment_report


class ExperimentReportTests(unittest.TestCase):
    def test_report_consolidates_existing_results_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "results.csv").write_text(
                "episode,action,raw_reward,calibrated_reward,tps,avg_latency_ms,p95_latency_ms,log_probability\n"
                '0,"{""type"": ""analyze"", ""table"": ""staff""}",0.1,1.0,100,5,8,-1.2\n', encoding="utf-8")
            diagnostic = {"episode": 0, "candidate_pool_size": 14, "selected_candidate_index": 1,
                "selected_action": {"type": "analyze", "table": "staff"},
                "candidates": [{"index": 0, "action": {"type": "no_op"}, "raw_reward": 0.0, "calibrated_reward": -1.0, "advantage": -1.0, "reward_components": {"tps": 0}},
                               {"index": 1, "action": {"type": "analyze", "table": "staff"}, "raw_reward": 0.1, "calibrated_reward": 1.0, "advantage": 1.0, "reward_components": {"tps": 0.1}},
                               {"index": 2, "action": {"type": "analyze", "table": "film"}, "raw_reward": 0.0, "calibrated_reward": 0.0, "advantage": 0.0, "reward_components": {}},
                               {"index": 3, "action": {"type": "no_op"}, "raw_reward": 0.0, "calibrated_reward": 0.0, "advantage": 0.0, "reward_components": {}}],
                "grpo_update": {"loss": 0.5, "loss_requires_grad": True, "mean_ratio": 1.0, "grad_norm": 0.2,
                                "trainable_parameter_tensors": 2, "nonzero_gradient_tensors": 1,
                                "changed_parameter_tensors": 1, "max_abs_parameter_delta": 0.01, "parameter_delta_norm": 0.02},
                "sampled_action_type_distribution": {"analyze": 2, "no_op": 2},
                "cumulative_action_type_distribution": {"analyze": 2, "no_op": 2}}
            (root / "grpo_diagnostics.jsonl").write_text(json.dumps(diagnostic) + "\n", encoding="utf-8")
            (root / "metadata.json").write_text('{"calibration": "river"}', encoding="utf-8")
            (root / "checkpoint").mkdir(); (root / "checkpoint" / "grpo_latest.json").write_text("{}", encoding="utf-8")
            report = write_experiment_report(root, model="qwen", episodes=1,
                                             config={"group_size": 4, "learning_rate": .0001, "seed": 0},
                                             model_config={"hf_model_path": "model", "lora_rank": 16})
            text = report.read_text(encoding="utf-8")
            self.assertIn("# GRPO Experiment Report", text)
            self.assertIn("Candidate pool size: 14", text)
            self.assertIn("RiVER/calibrated reward", text)
            self.assertIn("`{\"table\": \"staff\", \"type\": \"analyze\"}`", text)
            self.assertIn("loss.requires_grad", text)
            self.assertIn("Selected action types", text)
            self.assertIn("No recorded errors.", text)
            self.assertIn("Episode 0: selected analyze(table=staff)", text)


if __name__ == "__main__":
    unittest.main()
