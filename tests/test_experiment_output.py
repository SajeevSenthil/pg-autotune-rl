"""Tests for isolated real-training artifact serialization."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.experiment_output import write_real_run
from scripts.evaluation_pipeline import classify_results, discover_real_results


class ExperimentOutputTests(unittest.TestCase):
    def _write(self, directory: Path, trainer_name: str) -> dict[str, Path]:
        metrics = SimpleNamespace(tps=125.0, latency_avg=7.5, latency_p95=15.0, cpu_pct=None, memory_pct=None, disk_io=None)
        transition = SimpleNamespace(episode_id=0, action={"type": "no_op"}, raw_reward=.25, calibrated_reward=.75, log_prob=-1.2)
        trainer = SimpleNamespace(buffer=SimpleNamespace(transitions=[transition]))
        env = SimpleNamespace(config=SimpleNamespace(workload="lookup_customer_rentals.sql", container_name="pg-autotune-rl", host="127.0.0.1", port=5432, database="dvdrental"))
        return write_real_run(directory, model="qwen", trainer_name=trainer_name, episodes=1,
                              config={"seed": 9, "learning_rate": .001}, environment=env, trainer=trainer,
                              events=[{"action": {"type": "no_op"}, "reward": .25, "metrics": metrics}])

    def test_grpo_and_ppo_artifacts_are_isolated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); grpo = self._write(root / "qwen_grpo_river", "grpo"); ppo = self._write(root / "qwen_ppo", "ppo")
            self.assertNotEqual(grpo["checkpoint"], ppo["checkpoint"])
            self.assertNotEqual(grpo["checkpoint"] / "adapter", ppo["checkpoint"] / "adapter")
            self.assertTrue(grpo["results"].is_file()); self.assertTrue(ppo["trace"].is_file())

    def test_metadata_and_real_metrics_are_written_without_fake_resource_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = self._write(Path(temporary) / "qwen_grpo_river", "grpo")
            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            with paths["results"].open(newline="", encoding="utf-8") as handle: row = next(csv.DictReader(handle))
            self.assertEqual(metadata["trainer"], "grpo"); self.assertEqual(metadata["calibration"], "river")
            self.assertEqual(row["tps"], "125.0"); self.assertEqual(row["p95_latency_ms"], "15.0")
            self.assertEqual(row["cpu_pct"], ""); self.assertEqual(row["mem_pct"], ""); self.assertEqual(row["disk_io"], "")
            self.assertNotIn("dry_run", paths["results"].read_text(encoding="utf-8"))

    def test_grpo_result_is_accepted_and_classified_by_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); self._write(root / "qwen_grpo_river", "grpo")
            accepted, rejected = discover_real_results(root)
            self.assertEqual(len(accepted), 1); self.assertEqual(len(rejected), 1)  # trace is intentionally excluded.
            record = classify_results(accepted)["Qwen + RiVER"]
            self.assertEqual(record["p95_latency_ms"], 15.0); self.assertEqual(record["metadata"]["trainer"], "grpo")
