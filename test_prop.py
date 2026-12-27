import unittest
from itertools import combinations
from pathlib import Path

from fit4060 import load
from prop_model import describe, robust_center
from prop_predict import evaluate
from prop_score import aggregate, probability
from prop_trial import scenario
from tail_score import metrics


def row(i):
    s = {}
    for k, prev in [("a", None), ("b", "a"), ("c", None)]:
        s[k] = {
            "depth": 16000,
            "gap": 1,
            "between": [str(i) if k == "a" else "x"],
            "phase": "hot",
            "prev": prev,
            "loss": 5000 if i == 0 else 0,
            "safe": 5000,
            "protected": 0,
            "drop": int(i == 0),
        }
    return {
        "n": 500000,
        "total": 350000 + i,
        "states": s,
        "time": 2.0,
        "wall": 3.0,
        "inputs": {"a": 1},
    }


class PropTest(unittest.TestCase):
    def test_dispatch(self):
        m = {"seeds": [13, 71], "jitter_s": 0.003}
        nodes = [{"turn": 0, "gap": 0.1, "wait": []}, {"gate": "join", "gap": 0}]
        a = scenario(nodes, m, 1)
        self.assertEqual(a, scenario(nodes, m, 1))
        self.assertNotEqual(a, scenario(nodes, m, 2))
        self.assertTrue(0.1 <= a[0]["gap"] <= 0.103)
        self.assertEqual(a[1], nodes[1])
        self.assertEqual(nodes[0]["gap"], 0.1)

    def test_propagation(self):
        y = describe([row(i) for i in range(4)], "tlru")["events"]
        self.assertGreater(y["a"]["shock"], 0)
        self.assertEqual(y["b"]["local"], 0)
        self.assertGreater(y["b"]["shock"], 0)
        self.assertEqual(y["c"]["shock"], 0)
        self.assertEqual(y["b"]["regime"], "tail")

    def test_bounds(self):
        self.assertLess(robust_center([0, 0, 0, 80000]), 20000)
        self.assertEqual(robust_center([123] * 4), 123)
        with self.assertRaises(ValueError):
            describe([row(1)] * 3, "slru")

    def test_subsets(self):
        m = load(Path("presets/4060/prop.json"))
        rows = [row(i) for i in range(8)]
        a = evaluate(rows[:4], "tlru", m, False)
        b = evaluate(rows[:4], "tlru", m, True)
        self.assertEqual(a["methods"]["full"], b["methods"]["full"])
        self.assertEqual(a["seconds"], 8)
        self.assertEqual(probability(b, rows[:4], [row(0)])["changes"], 3)
        self.assertEqual(len(list(combinations(rows, 4))), 70)
        with self.assertRaises(ValueError):
            evaluate(rows[:5], "tlru", m, False)

    def test_strict(self):
        rows = [
            {
                "policy": str(i % 4),
                "floor": 0,
                "samples": 4,
                **metrics([100, 90, 110], 100, 1000),
            }
            for i in range(80)
        ]
        self.assertEqual(aggregate(rows)["passed"], 1)
        for r in rows[::4]:
            r["error"] = 0.35
        self.assertLess(aggregate(rows)["excess"], 0.15)
        self.assertEqual(aggregate(rows)["passed"], 0)
