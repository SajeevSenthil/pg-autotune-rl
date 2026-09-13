"""Evaluation-only tests for plan.md's real-result comparison pipeline."""
import csv
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate import build_evaluation


HEADER = "episode,condition,avg_latency_ms,tps,cpu_pct,mem_pct,raw_reward,calibrated_reward,seed,workload,checkpoint\n"


class EvaluationPipelineTests(unittest.TestCase):
    def write(self, root: Path, relative: str, content: str) -> None:
        target = root / relative; target.parent.mkdir(parents=True, exist_ok=True); target.write_text(content, encoding="utf-8")

    def table(self, root: Path) -> list[dict[str, str]]:
        outputs = build_evaluation(root, root / "evaluation")
        with outputs["table"].open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_river_and_naive_comparison_preserves_source_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            self.write(root, "ablation_reward_calibration/river_results.csv", HEADER + "2,river,5,200,1,1,.4,1,7,lookup,river.ckpt\n")
            self.write(root, "ablation_reward_calibration/naive_results.csv", HEADER + "2,naive,6,180,1,1,.3,.7,7,lookup,naive.ckpt\n")
            by_method = {row["method"]: row for row in self.table(root)}
            self.assertEqual(by_method["Qwen + RiVER"]["status"], "REAL")
            self.assertEqual(by_method["Qwen + Naive calibration"]["reward"], "0.7")
            self.assertIn("river_results.csv", by_method["Qwen + RiVER"]["source"])
            self.assertIn('"seed": "7"', by_method["Qwen + RiVER"]["metadata"])

    def test_qwen_glm_comparison_uses_each_real_backbone_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            self.write(root, "ablation_llm_backbone/qwen_results/results.csv", HEADER + "1,qwen,4,250,1,1,.5,.9,3,mix,q.ckpt\n")
            self.write(root, "ablation_llm_backbone/glm_results/results.csv", HEADER + "1,glm,5,225,1,1,.4,.8,3,mix,g.ckpt\n")
            by_method = {row["method"]: row for row in self.table(root)}
            self.assertEqual(by_method["Qwen + RiVER"]["tps"], "250.0")
            self.assertEqual(by_method["GLM + RiVER"]["tps"], "225.0")

    def test_missing_p95_stays_blank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            self.write(root, "results.csv", "setup,avg_latency_ms,tps,raw_reward,calibrated_reward\ndefault_postgres,5,100,.1,.1\n")
            row = next(row for row in self.table(root) if row["method"] == "Default PostgreSQL")
            self.assertEqual(row["p95_latency_ms"], "")

