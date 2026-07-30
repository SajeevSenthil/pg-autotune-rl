import unittest
from reward import calibrate_group, calibrate_naive, load_reward_weights, raw_score
class RewardTests(unittest.TestCase):
    def test_normalized_raw_score(self):
        score=raw_score({"tps":100,"avg_latency_ms":10,"p95_latency_ms":20},{"tps":120,"avg_latency_ms":8,"p95_latency_ms":16})
        self.assertAlmostEqual(score,.5*.2+.3*.2+.2*.2)
    def test_rank_calibration_differs_from_zscore(self):
        scores=[.01,.02,.03,100.0]
        self.assertEqual([round(item,6) for item in calibrate_group(scores)],[-1.0,-.333333,.333333,1.0])
        self.assertNotEqual(calibrate_group(scores),calibrate_naive(scores))
    def test_zero_baseline_is_safe_and_config_weights_are_loaded(self):
        self.assertEqual(raw_score({"tps": 0, "avg_latency_ms": 0, "p95_latency_ms": 0}, {"tps": 10, "avg_latency_ms": 1, "p95_latency_ms": 1}), 0.0)
        self.assertIn("throughput", load_reward_weights())
