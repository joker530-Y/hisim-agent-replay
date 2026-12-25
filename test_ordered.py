import unittest
from types import SimpleNamespace

from ordered_gate import Wave
from ordered_model import calibrate, estimate, interval, prefix_cuts, quantile
from ordered_replay import waves
from ordered_score import crps, interval_score, split


class TestOrder(unittest.TestCase):
    def test_gate(self):
        buf = Wave()
        a, b = (SimpleNamespace(rid=f"fixed.2.2.{i}") for i in range(2))
        other = SimpleNamespace(rid="sample")
        self.assertEqual(buf.accept(b), [])
        self.assertEqual(buf.accept(other), [other])
        self.assertEqual(buf.accept(a), [a, b])
        self.assertIsNone(buf.key)

    def test_duplicate(self):
        w = Wave()
        r = SimpleNamespace(rid="fixed.0.2.0")
        w.accept(r)
        with self.assertRaises(ValueError):
            w.accept(r)

    def test_dag(self):
        ns = [
            {"id": k, "wait": wait, "gap": 0}
            for k, wait in [
                ("a", []),
                ("b", [("a", "start")]),
                ("c", [("a", "end"), ("b", "end")]),
            ]
        ]
        self.assertEqual(waves(ns), [["a", "b"], ["c"]])
        self.assertEqual(waves(ns, 1), [["a"], ["b"], ["c"]])

    def test_join(self):
        j = {"id": "join", "gate": "join", "wait": [("a", "end")], "gap": 0}
        a = {"id": "a", "wait": [], "gap": 0}
        b = {"id": "b", "wait": [("join", "end")], "gap": 0.1}
        self.assertEqual(waves([b, a, j]), [["a"], ["join", "b"]])

    def test_cut(self):
        self.assertEqual(
            prefix_cuts(
                20, 55, [(0.20, 90, 60), (0.15, 60, 45), (0.12, 99, 50), (0.1, 45, 20)]
            ),
            [45, 55],
        )
        self.assertEqual(prefix_cuts(20, 20, [(0.1, 40, 20)]), [])

    def test_distribution(self):
        hs = [
            {
                "a": {"digest": "a", "prompt": 100, "hits": a, "cuts": [], "limit": 90},
                "b": {
                    "digest": "b",
                    "prompt": 100,
                    "hits": 90 - a,
                    "cuts": [],
                    "limit": 90,
                },
            }
            for a in (0, 45, 90)
        ]
        result = estimate(hs)
        self.assertEqual(result["pmf"], [[90, 1.0]])
        self.assertEqual(result["point"], 90)
        self.assertAlmostEqual(result["mass"]["a"]["partial"], 1 / 3)
        self.assertEqual(interval(result, 1), [88, 92])
        hs[1]["b"]["prompt"] = 80
        with self.assertRaises(ValueError):
            estimate(hs)

    def test_partial(self):
        hs = [
            {
                "x": {
                    "digest": "x",
                    "prompt": 500,
                    "limit": 450,
                    "hits": a,
                    "cuts": [150] if a == 50 else [],
                }
            }
            for a in (50, 50, 150)
        ]
        result = estimate(hs)
        self.assertEqual(result["binary"]["x"], 0)
        self.assertEqual(result["partial"]["x"], 50)
        self.assertEqual(result["adjusted"]["x"], 67)
        self.assertEqual(result["mass"]["x"]["partial"], 1)

    def test_split(self):
        r = split(3, [1, 3])
        self.assertEqual((r["bias"], r["variance"], r["mse"], r["pair"]), (1, 1, 2, 2))
        self.assertEqual(r["fixed_floor"], 1)

    def test_calibration(self):
        with self.assertRaises(ValueError):
            calibrate([1] * 8)
        self.assertEqual(calibrate(range(12)), 11)
        self.assertEqual(quantile([4, 2, 5], 0.95), 5)
        self.assertEqual(crps([1, 2], 2), 0.25)
        self.assertEqual(interval_score(0, 1, 2), 21)
