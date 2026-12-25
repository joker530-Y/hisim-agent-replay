import importlib.util
import itertools
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from matrix_score import CAPS, POLICIES, STRATEGIES, aggregate, cell, verify_choices
from matrix_trial import prepared, settings
from stress import compare


class MatrixScoring(unittest.TestCase):
    def test_aggregation_before_absolute_value(self):
        rows = [
            {"total": 80, "gpu_hits": 24, "sim_hits": 14},
            {"total": 20, "gpu_hits": 0, "sim_hits": 12},
        ]
        c = cell("lru", CAPS[0], rows)
        self.assertEqual((c["gpu_pct"], c["sim_pct"], c["error_pp"]), (24, 26, 2))
        self.assertEqual(cell("lru", CAPS[0], rows[:1])["signed_pp"], -12.5)

    def test_bad_counts(self):
        for total, s, g in [
            (0, 0, 0),
            (10, -1, 0),
            (10, 0, 11),
            (1, 0.1, 0),
            (1, False, 1),
        ]:
            with self.assertRaises(ValueError):
                cell("lru", 1, [{"total": total, "gpu_hits": g, "sim_hits": s}])
        with self.assertRaises(ValueError):
            cell("lru", 1, [])

    def test_grid(self):
        cells = [
            {"policy": p, "cap": c, "error_pp": 0}
            for p, c in itertools.product(POLICIES, CAPS)
        ]
        with self.assertRaises(ValueError):
            aggregate(cells[:-1])
        with self.assertRaises(ValueError):
            aggregate(cells[:-1] + [cells[0]])
        cells[0]["error_pp"] = 3
        result = aggregate(cells)
        self.assertEqual(result["mean_pp"], 0.25)
        self.assertFalse(result["target_met"])
        self.assertTrue(result["meets_public_excellent_and_pass_thresholds"])
        self.assertEqual(result["worst_combinations"], [["lru", 49152]])
        cells[0]["error_pp"] = 5.01
        self.assertFalse(aggregate(cells)["meets_public_pass_thresholds"])
        for c in cells:
            c["error_pp"] = 1
        self.assertFalse(aggregate(cells)["mean_under_1"])

    def test_policy_dispatch(self):
        for p in POLICIES:
            s = settings({"policies": POLICIES}, p, 81920)
            self.assertEqual(s["radix_eviction_policy"], p)
            self.assertFalse(s["enable_priority_scheduling"])
            self.assertEqual(s["max_total_num_tokens"], 81920)

    def test_priority_in_digest(self):
        spec = {"session": "x", "turn": 1, "prompt": 1, "output": 1, "hits": 0}
        with patch(
            "matrix_trial.plans", return_value=[[(spec, b"{}")], [(spec, b"{}")]]
        ):
            a, b = prepared({"priority_by_slot": [0, 1]})
        with self.assertRaises(ValueError):
            compare({"rows": [a[0][0]]}, {"rows": [b[0][0]]})

    def test_choices(self):
        choice = {
            "event": "choice",
            "node": 1,
            "strategy": "SLRUStrategy",
            "rank": [1, 2],
            "hits": 2,
            "alternatives": 2,
            "older": "0",
            "better": "0",
        }
        victim = {"event": "evict", "node": 1}
        self.assertEqual(verify_choices([choice, victim], "slru")["choices"], 1)
        for wrong in [
            {"better": "1"},
            {"hits": 1},
            {"strategy": "LRUStrategy"},
            {"node": 2},
        ]:
            with self.assertRaises(ValueError):
                verify_choices([{**choice, **wrong}, victim], "slru")


class UpstreamEviction(unittest.TestCase):
    def test_real_strategy_counterexamples(self):
        path = Path("research/sglang/python/sglang/srt/mem_cache/evict_policy.py")
        if not path.exists():
            self.skipTest("pinned SGLang checkout unavailable")
        spec = importlib.util.spec_from_file_location("upstream_policy", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old = SimpleNamespace(
            last_access_time=1,
            priority=3,
            hit_count=2,
            key=range(2048),
            _tlru_history_len=24000,
            _tlru_cached_prefix_len=2048,
        )
        new = SimpleNamespace(
            last_access_time=2,
            priority=1,
            hit_count=1,
            key=range(2048),
            _tlru_history_len=24000,
            _tlru_cached_prefix_len=24000,
        )
        for p, config in POLICIES.items():
            with self.subTest(p=p):
                policy = getattr(module, STRATEGIES[p])(**config)
                victim = min([old, new], key=policy.get_priority)
                self.assertIs(victim, old if p == "lru" else new)
                self.assertLess(
                    policy.get_priority(victim),
                    policy.get_priority(new if victim is old else old),
                )


class ExternalCounts(unittest.TestCase):
    def test_custom_capacities(self):
        from matrix_score import score_counts

        rows = [
            {
                "policy": p,
                "cap": str(c),
                "trial": "abc",
                "wave": str(w),
                "total": "20",
                "sim_hits": "10",
                "gpu_hits": "8" if w == 1 else "12",
            }
            for p, c, w in itertools.product(POLICIES, [128, 256], [1, 2])
        ]
        self.assertEqual(score_counts(rows, [128, 256])["mean_pp"], 0)
        for invalid in (
            rows[:-1],
            rows[1:] + [rows[1]],
            rows[:-2],
            [],
            rows + [rows[0]],
        ):
            with self.assertRaises(ValueError):
                score_counts(invalid, [128, 256])
        with self.assertRaises(ValueError):
            score_counts(rows)
