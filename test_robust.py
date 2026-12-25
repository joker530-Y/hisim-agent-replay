import unittest
from itertools import product
from statistics import mean

from robust_plan import CAPS, POLICIES, ROUNDS, TAGS, pool, schedule
from robust_score import noise, summarize, summary, variation


def fake_grid():
    cells = []
    for i, t, p, c in schedule():
        cells.append(
            {
                "round": i,
                "load": t,
                "policy": p,
                "cap": c,
                "sim_pct": 25.0,
                "gpu_pct": 25.0,
                "error_pp": 0.0,
                "total": 2560,
                "requests": 32,
                "mismatches": 0,
                "abs_request_pp": 0.0,
                "batch_mae_pp": 0.0,
            }
        )
    return cells


class Robust(unittest.TestCase):
    def test_grid_and_accounting(self):
        self.assertEqual(
            sorted(schedule()), sorted(product(ROUNDS, TAGS, POLICIES, CAPS))
        )
        cells = fake_grid()
        waves = [{**r, "wave": j} for j in range(1, 5) for r in cells]
        info, combos, batches = summarize(cells, waves)
        self.assertEqual(
            (
                info["round_success"],
                info["load_round_success"],
                len(combos),
                len(batches),
            ),
            (3, 6, 24, 96),
        )
        self.assertEqual(info["gpu_variation"]["variable_gpu"], 0)
        with self.assertRaises(ValueError):
            summarize(cells[:-1] + cells[:1], waves)

    def test_rounds_not_pooled(self):
        cells = fake_grid()
        selected = [
            r
            for r in cells
            if r["load"] == "mixed" and r["cap"] == 81920 and r["policy"] == "tlru"
        ]
        for row, y in zip(selected, [22, 25, 28], strict=True):
            row.update(gpu_pct=y, error_pp=abs(25 - y))
        item = variation(selected)[0]
        self.assertEqual(item["paired_mae_pp"], 2)
        self.assertEqual(item["bias_pp"], 0)
        self.assertEqual(item["gpu_pair_pp"], 4)
        self.assertEqual(item["gpu_sd_pp"], 3)
        self.assertEqual(item["gpu_range_pp"], 6)
        self.assertEqual(item["gpu_fixed_floor_pp"], 2)
        self.assertEqual(noise([item])["passing_all_rounds"], 0)
        with self.assertRaises(ValueError):
            variation(selected[:2])
        with self.assertRaises(ValueError):
            variation(selected[:2] + selected[:1])

    def test_inclusive_thresholds(self):
        cells = fake_grid()
        for r in cells[:3]:
            r["error_pp"] = 1.01
        s = summary(cells)
        self.assertEqual(s["pass_count"], 69)
        self.assertGreaterEqual(s["pass_rate"], 0.95)
        self.assertFalse(s["all_goals"])
        cells[3]["error_pp"] = 1.01
        self.assertLess(summary(cells)["pass_rate"], 0.95)
        for r in cells:
            r["error_pp"] = 0.3
        self.assertTrue(summary(cells)["all_goals"])
        cells[0]["error_pp"] = 1
        self.assertEqual(summary(cells)["pass_count"], 72)
        self.assertGreater(mean(r["error_pp"] for r in cells), 0.3)
        self.assertFalse(summary(cells)["all_goals"])

    def test_seen_parent_excludes_child_and_no_cross_session(self):
        def event(s, j):
            return {
                "session_id": s,
                "event_index": j,
                "tool_gap_s": 1,
                "type": "s",
                "in": 4096,
                "out": 5,
            }

        a, b = (event("12345678bb/2", j) for j in range(2))
        self.assertEqual(len(pool([a, b], set())), 1)
        self.assertFalse(pool([a, b], {"12345678"}))
        self.assertFalse(pool([a, event("12345678bb/3", 1)], set()))
        self.assertFalse(pool([a, {**b, "tool_gap_s": None}], set()))
        self.assertFalse(pool([a, {**b, "type": "subagent"}], set()))
