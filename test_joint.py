import unittest

from joint_model import choose, forecast, graph, interval, quantile, rollout, transition
from joint_score import floor_pp
from tail_score import metrics


def scenario(hits, drop=0, phase="warm"):
    states = {
        "a": {
            "prev": None,
            "depth": 9000,
            "drop": drop,
            "loss": drop * 9000,
            "phase": phase,
        },
        "b": {
            "prev": "a",
            "depth": 9500,
            "drop": 1 - drop,
            "loss": (1 - drop) * 8000,
            "phase": phase,
        },
    }
    return {"total": hits, "n": 1000000, "inputs": {"a": 1}, "states": states}


class JointTests(unittest.TestCase):
    def test_stop(self):
        stable = [scenario(450000)] * 3
        self.assertEqual(choose(stable + [scenario(600000)] * 4), 3)
        varying = stable[:2] + [scenario(455000)]
        self.assertEqual(choose(varying), 5)
        self.assertEqual(choose(varying + stable[:2]), 5)
        self.assertEqual(choose(varying + [scenario(480000)] * 2), 7)
        with self.assertRaises(ValueError):
            choose(stable[:2])

    def test_branches(self):
        nodes = [
            {"id": k, "turn": i, "session": s, "input_ids": v}
            for i, (k, s, v) in enumerate(
                [("a", "x", [1, 2]), ("b", "y", [1, 2]), ("c", "x", [1, 2, 3])]
            )
        ]
        self.assertEqual(graph(nodes), {"a": (None, 0), "b": (None, 0), "c": ("a", 2)})

    def test_transition(self):
        rows = [scenario(400000), scenario(440000, 1, "hot")]
        self.assertGreater(
            transition("b", rows, "any", 0, {}), transition("b", rows, "any", 1, {})
        )
        ordered = rollout(rows, {}, True)
        self.assertLess(ordered["a"][0], ordered["a"][1])
        self.assertGreater(ordered["b"][0], ordered["b"][1])
        self.assertEqual(len(set(rollout(rows, {}, False)["a"])), 1)
        self.assertNotEqual(ordered, rollout(rows, {}, True, False))

    def test_stable(self):
        rows = [scenario(450000) for _ in range(3)]
        out = forecast(rows, {})
        self.assertEqual(out["point"], 450000)
        self.assertTrue(all(0 < p < 1 for p in out["prob"].values()))
        rows[-1]["inputs"]["a"] = 2
        with self.assertRaises(ValueError):
            forecast(rows, {})

    def test_floor(self):
        hits = [0, 1, 2, 5]
        floor = floor_pp(hits, 100)
        self.assertEqual(floor, 1.5)
        self.assertTrue(
            all(sum(abs(v - p) for v in hits) / 4 >= floor for p in range(101))
        )

    def test_asymmetric(self):
        x = {"point": 90, "n": 100, "lo_scale": 5, "hi_scale": 20}
        triple = interval(x, {"lower": 1.01, "upper": 1})
        self.assertEqual(triple, [90, 84, 100])
        self.assertEqual(metrics(triple, 84, 100)["covered"], 1)
        self.assertEqual(metrics(triple, 83, 100)["score"], 56)
        self.assertEqual(quantile(range(1, 100), 0.95), 95)
        with self.assertRaises(ValueError):
            quantile([1, 2], 0.95)
