import unittest

from streak_four import control
from streak_model import ages, band, bucket, choose, forecast, losses
from streak_trace import divergence, first


def seq(length=10, loss=8000, n=300000):
    states = {
        str(i): {
            "prev": str(i - 1),
            "drop": int(loss >= 4096),
            "loss": loss,
            "phase": "hot",
            "depth": 16000,
        }
        for i in range(length)
    }
    return {"n": n, "total": n - length * loss, "inputs": {"x": 1}, "states": states}


class StreakTest(unittest.TestCase):
    def test_four_control(self):
        model = {"prior": {}, "calibration": {"q": 2}}
        rows = [dict(seq(), time=12.5, wall=18) for _ in range(4)]
        rec = control(rows, "tlru", model)
        self.assertEqual((rec["samples"], rec["wall"], rec["seconds"]), (4, 72, 50))
        with self.assertRaises(ValueError):
            control(rows + rows[:1], "tlru", model)

    def test_reset(self):
        row = seq()
        row["states"]["3"]["drop"] = 0
        self.assertEqual(list(ages(row).values()), [1, 2, 3, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(
            [bucket(a) for a in [0, 1, 2, 3, 4, 5, 6, 9]], [0, 1, 2, 3, 3, 3, 6, 6]
        )

    def test_recovery(self):
        rows = [seq()] * 3 + [seq(10, 0)]
        y = losses(rows, "slru", {}, "full")
        for i in range(1, 10):
            x = y[str(i)]
            self.assertAlmostEqual(
                x["recovery"] + x["continued"], y[str(i - 1)]["drop"]
            )
            self.assertTrue(0 <= x["loss"] <= 16000)
        self.assertLess(y["2"]["loss"], losses(rows, "slru", {}, "binary")["2"]["loss"])
        self.assertNotEqual(y, losses(rows, "slru", {}, "memoryless"))

    def test_risk(self):
        stable = seq(loss=0)
        self.assertEqual(choose([stable] * 3 + [seq()] * 2, "slru"), 3)
        self.assertEqual(choose([seq()] * 3, "slru"), 4)
        self.assertEqual(choose([seq()] * 4, "slru"), 5)
        self.assertEqual(choose([seq()] * 4, "lru"), 4)
        self.assertEqual(choose([seq()] * 4 + [stable], "lru"), 4)
        with self.assertRaises(ValueError):
            choose([stable], "lru")

    def test_interval(self):
        y = forecast([seq()] * 4, "priority", {})
        p, lo, hi = band(y, {"q": 1000})
        self.assertEqual((lo, hi), (0, 300000))
        self.assertTrue(lo <= p <= hi)
        with self.assertRaises(ValueError):
            forecast([seq(), dict(seq(), inputs={})], "priority", {})

    def test_alignment(self):
        self.assertEqual(first([], []), 0)
        self.assertEqual(first([1, 2], [1]), 2)
        a = {
            "dispatch": ["a", "b"],
            "arrival": ["a", "b"],
            "order": ["a", "b"],
            "batch": [],
            "cut": [],
            "step": {"a": 1, "b": 2},
            "observed": {"a": {"hits": 0, "loss": 0}, "b": {"hits": 6000, "loss": 0}},
        }
        links = {"a": (None, 0), "b": ("a", 6000)}
        self.assertEqual(divergence(a, a, links)["major_turn"], 0)
        b = dict(
            a,
            order=["b", "a"],
            observed={"a": a["observed"]["a"], "b": {"hits": 0, "loss": 6000}},
        )
        x = divergence(a, b, links)
        self.assertEqual(
            (x["first_order"], x["first_hit"], x["delta"], x["different_gap"]),
            (1, 1, -6000, 1),
        )
