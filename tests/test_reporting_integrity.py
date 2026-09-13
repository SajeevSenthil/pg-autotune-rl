"""Fail-closed reporting tests: research plots may use genuine results only."""
import tempfile
import unittest
import importlib.util
from pathlib import Path

from scripts.evaluation_pipeline import discover_real_results
from scripts.evaluate import build_evaluation
from scripts.generate_report import generate_reports


HEADER = "episode,condition,avg_latency_ms,tps,cpu_pct,mem_pct,raw_reward,calibrated_reward\n"
REAL_ROW = "0,river,8.5,120.0,22.0,33.0,0.12,1.0\n"
DRY_ROW = "0,river_dry_run,9.2,108.0,0.0,0.0,0.08,1.0\n"


class ReportingIntegrityTests(unittest.TestCase):
    def _write(self, root: Path, relative: str, content: str) -> Path:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def test_dry_run_data_is_rejected_without_creating_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            self._write(root, "ablation/river_results.csv", HEADER + DRY_ROW)
            accepted, rejected = discover_real_results(root)
            self.assertEqual(accepted, [])
            self.assertIn("exploratory", rejected[0][1])

    def test_mixed_real_and_dry_run_data_never_mixes_the_offender(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            real = self._write(root, "real/results.csv", HEADER + REAL_ROW)
            dry = self._write(root, "ablation/river_results.csv", HEADER + DRY_ROW)
            accepted, rejected = discover_real_results(root)
            self.assertEqual([item.path for item in accepted], [real])
            self.assertEqual(rejected[0][0], dry)

    def test_real_results_are_discovered(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            result = self._write(root, "ablation/river_results.csv", HEADER + REAL_ROW)
            accepted, rejected = discover_real_results(root)
            self.assertEqual([item.path for item in accepted], [result]); self.assertEqual(rejected, [])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib") and importlib.util.find_spec("pandas"), "requires reporting dependencies")
    def test_real_results_render_with_real_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            self._write(root, "ablation/river_results.csv", HEADER + REAL_ROW)
            generated = generate_reports(root, root / "reports")
            self.assertEqual(len(generated), 1)
            self.assertTrue(generated[0].is_file())
            self.assertGreater(generated[0].stat().st_size, 0)

    def test_synthetic_trace_and_placeholder_content_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            trace = self._write(root, "ablation/trace.csv", HEADER + REAL_ROW)
            _, rejected = discover_real_results(root)
            self.assertEqual(rejected[0][0], trace)
            placeholder = self._write(root, "ablation/results.csv", HEADER + "0,placeholder,8,100,0,0,0,0\n")
            _, rejected = discover_real_results(root)
            self.assertIn(placeholder, [item[0] for item in rejected])

    def test_final_table_reports_missing_without_fabricating_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiments"
            self._write(root, "results.csv", "setup,avg_latency_ms,tps,cpu_pct,memory_pct,raw_reward,calibrated_reward\n" + "default_postgres,8.5,120,,,0.12,0.12\n")
            output = build_evaluation(root, root / "evaluation")["table"].read_text(encoding="utf-8")
            self.assertIn("Default PostgreSQL,REAL,0.12,120.0,8.5,,", output)
            self.assertIn("Qwen + RiVER,MISSING,,,,,,", output)
