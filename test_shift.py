import unittest
from pathlib import Path

from fit4060 import load
from shift_extreme import generate
from shift_model import MODES, candidates, distance, distribution, transfer
from shift_predict import select_model
from test_prop import row


class ShiftTest(unittest.TestCase):
    def test_distance(self):
        self.assertEqual(distance([1, 0], [1, 0]), 0)
        self.assertEqual(distance([1, 0], [0, 1]), 1)
        with self.assertRaises(ValueError):
            distance([1], [])
        a = {
            "events": {
                "k": {
                    "depth": 5000,
                    "loss": 3000,
                    "shock": 0.7,
                    "phase": 4,
                    "spread": 1,
                }
            }
        }
        self.assertEqual(distribution(a), [0.0] * 17 + [1.0])
        with self.assertRaises(ValueError):
            distribution({"events": {}})

    def test_transfer(self):
        bank = [
            {"policy": "tlru", "hist": [1.0, 0.0], "scale": 1.0, "bias": 1.0},
            {"policy": "tlru", "hist": [0.0, 1.0], "scale": 1.0, "bias": -1.0},
        ]
        self.assertGreater(transfer([1.0, 0.0], "tlru", bank)[0], 0)
        self.assertLess(transfer([0.0, 1.0], "tlru", bank)[0], 0)
        self.assertGreater(transfer([0.5, 0.5], "tlru", bank)[1], 1.0)

    def test_generator(self):
        for kind in ["burst", "resume"]:
            a = generate(kind, 10, 2, 2, 2)
            self.assertEqual(a, generate(kind, 10, 2, 2, 2))
            self.assertEqual(len(a), 11)
            self.assertEqual(len(a[-1]["wait"]), 2)
            self.assertLess(max(len(r["input_ids"]) + r["output"] for r in a), 32768)
        with self.assertRaises(ValueError):
            generate("bad")

    def test_exclusion(self):
        models = load(Path("presets/4060/shift.json"))
        for tag, model in models.items():
            self.assertFalse(any(x["tag"] == tag for x in model["bank"]))
        with self.assertRaises(ValueError):
            select_model(models, "other", [models["default"]["roots"][0]])
        rows = [row(i) for i in range(4)]
        for p in ["lru", "tlru", "slru", "priority"]:
            a = candidates(rows, p, models["default"])
            b = candidates(rows, p, models["default"], False)
            self.assertEqual(a["methods"]["transfer"], b["methods"]["transfer"])
            self.assertEqual(set(a["methods"]), set(MODES))
            for center, lo, hi in a["methods"].values():
                self.assertTrue(0 <= lo <= center <= hi <= a["n"])


class RegressionGateTest(unittest.TestCase):
    def test_gate(self):
        from shift_regression import summarize
        from verify_shift_results import CODES

        rows = [
            {
                "seeds": k,
                "passed": int(i < 63),
                "mae": 0.25,
                "floor": 0.1,
                "excess": 0.15,
                "width": 2,
                "interval_score": 2,
                "coverage": 0.95,
                "samples": 4,
                "lru": 0.1,
                "slru": 0.1,
                "tlru": 0.3,
                "priority": 0.1,
            }
            for i, k in enumerate(CODES)
        ]
        self.assertTrue(summarize(rows)["ok"])
        rows[0]["passed"] = 0
        self.assertFalse(summarize(rows)["ok"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
