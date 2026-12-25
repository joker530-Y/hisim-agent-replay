import json
import unittest
from unittest.mock import patch

from stress import compare, count, prepare, validate
from test_weka import sample


class ConcurrentTests(unittest.TestCase):
    def test_isolation_and_branch_changes(self):
        trace = sample()
        trace["requests"][2]["hash_ids"][0] = 9
        with patch("stress.select", return_value=trace):
            a, b = [
                [json.loads(body)["input_ids"] for _, body in prepare("root", slot)]
                for slot in (0, 1)
            ]
        self.assertEqual(a[0][:4], a[1][:4])
        self.assertNotEqual(a[0][0], a[2][0])
        self.assertNotEqual(a[0][0], b[0][0])

    def test_early_turn(self):
        row = {"rid": "a", "session": "x", "turn": 1, "start": 0, "end": 1, "gap": 0}
        with self.assertRaisesRegex(ValueError, "dependency"):
            validate([row, dict(row, rid="b", turn=2, gap=1, start=1.1, end=2)])

    def test_sequential_is_not_concurrent(self):
        row = {"rid": "a", "session": "x", "turn": 1, "start": 0, "end": 1, "gap": 0}
        with self.assertRaisesRegex(ValueError, "concurrent"):
            validate([row, dict(row, rid="b", session="y", start=1, end=2)])
        self.assertEqual(
            validate([row, dict(row, rid="b", session="y", start=0.9, end=2)]), 2
        )

    def test_equal_totals_can_hide_divergence(self):
        row = {
            "session": "x",
            "digest": "a",
            "prompt": 100,
            "output": 10,
            "turn": 1,
            "hits": 0,
        }
        sim = {"rows": [row, dict(row, turn=2, hits=80)], "evicted": 12}
        gpu = {"rows": [dict(row, hits=80), dict(row, turn=2)], "evicted": 20}
        r = compare(sim, gpu)
        self.assertEqual(r["error_pp"], 0)
        self.assertEqual(r["weighted_request_error_pp"], 80)
        gpu["rows"][0]["digest"] = "b"
        with self.assertRaisesRegex(ValueError, "unpaired"):
            compare(sim, gpu)

    def test_counter_in_scientific_notation(self):
        self.assertEqual(
            count(['sglang:evicted_tokens_total{tp_rank="0"} 1.2e+06']), 1200000
        )
