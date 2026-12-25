import unittest
from itertools import permutations

from prefix_extract import features
from prefix_model import bucket, fit, predict, probability, weighted_median
from weighted_study import measures


def event(h, phase=1):
    return {
        "hit": h,
        "phase": phase,
        "wait": 2,
        "calls": 13,
        "lag": 1,
        "touches": int(h > 0),
        "first": 8192 if h else 0,
        "lost": 8192 if h == 0 else 1024,
        "last_drop": 0.5,
        "recent": 8192,
        "erased": h == 0,
    }


def draw(h):
    return {"A-1": [{"hit": 0}, event(h)]}


def sample(values):
    return {"draws": [draw(x) for x in values]}


WAVES = {"A-1": {"total": 32768, "repeat": False, "limits": [0, 8192]}}
ORDERS = {"A": [[0, 1, 2, 3]]}


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.model = fit([sample([0] * 3), sample([7168] * 3)], WAVES)

    def test_cold_and_root(self):
        rows = [{"rid": "cold", "hits": 0}, {"rid": "x", "hits": 0}]
        trace = [
            {"event": "arrival", "rid": "x", "t": 1.0, "refresh": 33},
            {"event": "evict", "tag": 44, "t": 1.1, "depth": 8192, "size": 8192},
            {"event": "match", "rid": "x", "tag": 44, "t": 1.2, "hit": 0},
            {"event": "step", "rids": ["x"], "t": 1.4, "refresh": 46},
        ]
        evidence = features(rows, [0, 8192], trace)
        self.assertNotIn("erased", evidence[0])
        self.assertTrue(evidence[1]["erased"])
        self.assertEqual(evidence[1]["lost"], 8192)
        self.assertEqual(evidence[1]["phase"], 1)
        with self.assertRaises(ValueError):
            features([{"rid": "x", "hits": 8193}], [8192], trace)

    def test_no_whole_prefix_if_partial(self):
        self.assertEqual(bucket([event(0, 12)], 8192), "sweep")
        self.assertEqual(bucket([event(7168, 31)], 8192), "edge")
        self.assertEqual(bucket([event(7168, 0)], 8192), "edge")
        self.assertAlmostEqual(
            probability([event(h) for h in [0, 2048, 4096]], 8192, self.model), 0.375
        )
        self.assertLess(
            probability([event(7168, 9)] * 3, 8192, self.model),
            probability([event(7168, 0)] * 3, 8192, self.model),
        )

    def test_training_holdout(self):
        with self.assertRaises(ValueError):
            fit([sample([0] * 3)], WAVES)
        self.assertEqual(self.model["edge-hit"]["flips"], 0.5)
        self.assertEqual(self.model["edge-miss"]["flips"], 0.5)
        self.assertAlmostEqual(self.model["edge-miss"]["p_flip"], 0.625 / 1.5)

    def test_envelope_and_no_cold(self):
        for h in [0, 7168]:
            points, log = predict(sample([h] * 3)["draws"], WAVES, ORDERS, self.model)
            self.assertEqual(len(log["A-1"]["risks"]), 1)
            p = points["A-1"]
            self.assertEqual(p["lower"], 0)
            self.assertTrue(p["point"] <= p["upper"] <= 25)
            self.assertGreaterEqual(p["upper"], 100 * 7168 / 32768)
        with self.assertRaises(ValueError):
            predict([draw(0)], WAVES, ORDERS, self.model)

    def test_trajectory_order_invariant(self):
        for x in permutations([0, 2048, 7168]):
            p, _ = predict(sample(x)["draws"], WAVES, ORDERS, self.model)
            self.assertEqual(p["A-1"]["point"], 6.25)
        self.assertEqual(weighted_median([4, 6], [1, 1]), 5)
        with self.assertRaises(ValueError):
            weighted_median([0], [0])

    def test_strict_not_pooled(self):
        points = {f"A-{i}": {"point": 0, "lower": 0, "upper": 0} for i in range(10)}
        ref = {"A7": {k: int(k == "A-0") for k in points}}
        stats, _ = measures(points, ref, {"volatile": ["A-0"]})
        self.assertTrue(stats["passed"])
        self.assertFalse(stats["strict_pass"])
