"""Fast deterministic coverage for Phase 6 experiment runners."""
import csv
import tempfile
import unittest
from pathlib import Path
from experiments.ablation_utils import RESULT_FIELDS
from experiments.ablation_reward_calibration.run import run as run_calibration
from experiments.ablation_llm_backbone.run import run as run_backbones
from experiments.ablation_workload_shift.run import condition_for_episode, run as run_shift
from reward.river_calibration import calibrate_group, calibrate_naive

class AblationTests(unittest.TestCase):
    def test_calibration_outputs_schema_and_distinct_conditions(self):
        with tempfile.TemporaryDirectory() as d:
            run_calibration(2, 3, True, Path(d))
            rows=[list(csv.DictReader((Path(d)/f"{name}_results.csv").read_text().splitlines())) for name in ("river","naive")]
        self.assertEqual(tuple(rows[0][0]), RESULT_FIELDS); self.assertNotEqual(rows[0][0]["condition"],rows[1][0]["condition"])
        self.assertNotEqual(calibrate_group([0, .01, .02, 10]), calibrate_naive([0, .01, .02, 10]))
    def test_backbones_have_identical_schema(self):
        with tempfile.TemporaryDirectory() as d:
            paths=run_backbones(2, 0, True, Path(d)); headers=[next(csv.reader(path.read_text().splitlines())) for path in paths]
        self.assertEqual(headers[0],headers[1]); self.assertEqual(tuple(headers[0]),RESULT_FIELDS)
    def test_shift_boundary_and_determinism(self):
        self.assertEqual([condition_for_episode(i,4) for i in range(4)],["pre_shift","pre_shift","post_shift","post_shift"])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.csv"; first=run_shift(4,2,True,p); second=run_shift(4,2,True,Path(d)/"b.csv")
        self.assertEqual(first,second)
