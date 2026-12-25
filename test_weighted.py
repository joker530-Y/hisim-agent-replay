import unittest
from itertools import permutations

from weighted_export import compare, volatile
from weighted_lock import choose
from weighted_modes import forecast, schedule, states, uncertainty
from weighted_study import measures


class WeightedTest(unittest.TestCase):
    def test_l1_and_tie(self):
        data = [{"A-1": x} for x in [1, 1, 9, 9]]
        for n, expected in ((3, 1), (4, 5)):
            out = compare({"A": data[:n]}, {"A": [[1]]}, 0.8)
            self.assertEqual(
                out["weighted_l1"]["predictions"]["A-1"]["point"], expected
            )

    def test_root_disjoint_and_limits(self):
        events = []
        for root, gap, y in [
            ("previous", 1, 120),
            ("fresh001", 3, 400),
            ("fresh002", 4, 240),
            ("fresh003", 2, 401),
        ]:
            events.extend(
                {
                    "session_id": root + "/1",
                    "event_index": i,
                    "tool_gap_s": gap if i else None,
                    "in": 8000,
                    "out": y,
                    "type": "n",
                }
                for i in range(2)
            )
        windows = choose(events, {"previous"})
        self.assertEqual([x["key"] for x in windows], ["fresh001/1"])

    def test_probabilities_and_permutation(self):
        data = [{"A-1": x} for x in (0, 0, 20)]
        for sample in permutations(data):
            points, log = forecast(sample, [[1]])
            self.assertAlmostEqual(points["A-1"]["point"], 7.5)
            self.assertAlmostEqual(sum(p for _, _, p in log[0]["states"]), 1)
        self.assertEqual(len(states([[0, 2, 3.99]])), 1)

    def test_repeat_prior(self):
        sample = [{"A-1": x, "A-2": y} for x, y in [(10, 12), (10, 12), (4, 26)]]
        points, log = forecast(sample, [[1], [1]])
        unpaired, _ = forecast(sample, [[1], [2]])
        self.assertGreater(points["A-2"]["point"], unpaired["A-2"]["point"])
        self.assertLess(points["A-1"]["point"], unpaired["A-1"]["point"])
        self.assertEqual(len(log), 1)

    def test_budget_and_sentinel(self):
        stable = [{"A-1": 4}] * 3
        variable = [{"B-1": v} for v in (6, 6, 24)]
        self.assertEqual(uncertainty(stable), 0)
        self.assertEqual(schedule({"A": stable, "B": variable}), ["B04", "B05", "A04"])
        self.assertEqual(schedule({"A": stable, "B": variable[:1] * 3}), [])
        with self.assertRaises(ValueError):
            schedule({"A": stable, "B": variable[:2]})

    def test_margin_and_subset(self):
        data = {"A": [{"A-1": 0, "A-2": v} for v in (99, 100, 99)]}
        out = compare(data, {"A": [[1], [2]]}, 1.4)
        self.assertEqual(volatile(data), ["A-2"])
        self.assertEqual(volatile(data, 2), [])
        raw = out["weighted"]["predictions"]
        adjusted = out["calibrated"]["predictions"]
        for k in raw:
            self.assertEqual(adjusted[k]["point"], raw[k]["point"])
            self.assertTrue(
                0
                <= adjusted[k]["lower"]
                <= raw[k]["lower"]
                <= raw[k]["upper"]
                <= adjusted[k]["upper"]
                <= 100
            )

    def test_strict_scoring(self):
        forecast = {"A-1": {"point": 0, "lower": 0, "upper": 1}}
        result, _ = measures(forecast, {"A1": {"A-1": 0.8}}, {"volatile": []})
        self.assertFalse(result["passed"])
        self.assertIsNone(result["strict_pass"])
        result, _ = measures(forecast, {"A1": {"A-1": 0.79}}, {"volatile": ["A-1"]})
        self.assertTrue(result["strict_pass"])
