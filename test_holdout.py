import json
import unittest
from unittest.mock import patch

from holdout_report import metrics
from holdout_run import schedule
from stress import prepare
from test_weka import sample


class HoldoutTests(unittest.TestCase):
    def test_exact_slice_and_gap(self):
        with patch("stress.select", return_value=sample()):
            p = prepare("root", 31, window=(1, 2), stride=32)
            self.assertEqual([s["gap"] for s, b in p], [0, 1])
            self.assertEqual([s["prompt"] for s, b in p], [8, 12])
            self.assertEqual(
                [json.loads(b)["input_ids"][0] for s, b in p], [151031] * 2
            )
            with self.assertRaises(ValueError):
                prepare("root", 31, window=(2, 2), stride=32)

    def test_persistent_namespace(self):
        t = sample()
        t["requests"][1]["hash_ids"][0] = 5
        with patch("stress.select", return_value=t):
            sets = [
                {
                    json.loads(b)["input_ids"][0]
                    for s, b in prepare("root", i, stride=32)
                }
                for i in range(32)
            ]
        self.assertEqual(len(set.union(*sets)), 64)

    def test_stream_and_repeats(self):
        trial = schedule()
        self.assertEqual([g for k, g, c in trial[:8]], list(range(8)))
        self.assertEqual([j for j, (_, g, c) in enumerate(trial) if c], [0, 9, 10])
        self.assertEqual(trial[8], ("hot", 7, False))

    def test_threshold_and_equal_weight(self):
        row = {
            "requests": 2,
            "total": 100,
            "sim_hits": 0,
            "gpu_hits": 0,
            "gpu_evicted": 0,
            "differences": [],
            "weighted_request_error_pp": 2,
            "error_pp": 0,
        }
        result = metrics([row, dict(row, total=1000, error_pp=1)])
        self.assertEqual(result["ge1"], 1)
        self.assertEqual(result["mean_pp"], 0.5)
        self.assertEqual(result["request_mean_pp"], 2)
