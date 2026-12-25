import unittest
from itertools import product

from branch_blind import TAGS, schedule
from branch_model import distance, forecast, history, medoid, order_key
from branch_score import stats
from branch_sim import clock, jobs
from matrix_trial import CAPS, POLICIES


def sample(hit, previous=None, cut=6):
    return {
        "victims": [(1, 2048, 2048), (1, 0, 2048), (2, 0, 123)],
        "carry": {1: previous},
        "input": 32000,
        "rows": [
            {
                "tag": 1,
                "hit": hit,
                "cut": cut,
                "session": "a",
                "turn": 1,
                "digest": "x",
                "reused": True,
            }
        ],
    }


class Branch(unittest.TestCase):
    def test_order(self):
        a = order_key(sample(3))
        self.assertEqual(a, [(1, 0), (2, 0)])
        self.assertEqual(distance(a, a), 0)
        self.assertEqual(distance([], a), 1)
        self.assertGreater(distance(a, a[::-1]), 0)
        self.assertEqual(
            medoid({"base": a[::-1], "central": a, "slow": a})[0], "central"
        )

    def test_carry_before_new_step(self):
        events = []
        batches = []
        for j in range(2):
            rid = f"id{j}"
            hit = 4096 * j
            events.extend(
                [
                    {"event": "arrival", "refresh": 30, "rid": rid, "t": j},
                    {"event": "match", "rid": rid, "tag": 7, "hit": hit},
                    {"event": "step", "rids": [rid], "refresh": 33, "t": j + 0.1},
                ]
            )
            if j == 0:
                events.append(
                    {
                        "event": "evict",
                        "depth": 6144,
                        "size": 2048,
                        "locks": 0,
                        "tag": 7,
                    }
                )
            batches.append(
                (
                    {
                        "rows": [
                            {
                                "rid": rid,
                                "hits": hit,
                                "session": "a",
                                "turn": 1,
                                "digest": "x",
                                "prompt": 8192,
                            }
                        ]
                    },
                    [],
                )
            )
        w = history(events, batches)
        self.assertEqual(w[1]["carry"][7], 4096)
        self.assertEqual(w[1]["rows"][0]["cut"], 4096)
        self.assertEqual(w[1]["rows"][0]["refresh_steps"], 3)
        self.assertFalse(w[0]["rows"][0]["reused"])
        events[3]["locks"] = 1
        with self.assertRaises(ValueError):
            history(events, batches)

    def test_routing(self):
        data = {
            "base": [sample(0, 1024)],
            "central": [sample(4096, 4096)],
            "slow": [sample(4096, 4096)],
        }
        row = forecast(data)[0]["rows"][0]
        self.assertEqual((row["mode"], row["pred"]["adaptive"]), ("cross-wave", 2048))
        data["base"] = [sample(0, 4096, 0)]
        self.assertAlmostEqual(forecast(data)[0]["totals"]["adaptive"], 8192 / 3)
        data["base"][0]["rows"][0]["digest"] = "changed"
        with self.assertRaises(ValueError):
            forecast(data)

    def test_one_policy(self):
        self.assertEqual(jobs("blind", "slru"), ["base"])
        self.assertEqual(
            set(forecast({"base": [sample(128)]})[0]["totals"].values()), {128}
        )
        with self.assertRaises(ValueError):
            forecast({"base": [sample(1)], "slow": [sample(0)]})

    def test_clock(self):
        m = {
            "decode": [0.02] * 4,
            "decode_cost": 0.001,
            "base": 0.1,
            "tail": 0.05,
            "mixed": 1,
            "slope": 0.5,
        }
        scaled = clock(m, 1.1, 1.2)
        self.assertEqual(m["base"], 0.1)
        self.assertAlmostEqual(scaled["decode"][1] + 0.001, 0.021 * 1.2)

    def test_blind_grid(self):
        self.assertEqual(
            sorted(schedule()), sorted(product([1, 2, 3], TAGS, POLICIES, CAPS))
        )

    def test_thresholds(self):
        rows = [
            {"error_pp": 0.0, "request_abs_pp": 0.0, "signed_pp": 0.0, "policy": p}
            for _, _, p, _ in schedule()
        ]
        self.assertTrue(stats(rows)["all_goals"])
        rows[0]["error_pp"] = 0.81
        self.assertGreaterEqual(stats(rows)["rate"], 0.98)
        self.assertFalse(stats(rows)["all_goals"])
        rows[1]["error_pp"] = 0.81
        self.assertLess(stats(rows)["rate"], 0.98)


class AdaptiveRefinement(unittest.TestCase):
    def test_threshold(self):
        from branch_finalize import apply
        from branch_refine import trigger

        traces = {
            "base": [sample(0, 0, 0)],
            "central": [sample(2048, 0, 2048)],
            "slow": [sample(6144, 0, 6144)],
        }
        output = forecast(traces)
        self.assertTrue(trigger(output))
        apply(output, [sample(4096)])
        self.assertEqual(output[0]["totals"]["refined"], 4096)
        traces["slow"] = [sample(2048, 0, 2048)]
        self.assertFalse(trigger(forecast(traces)))
