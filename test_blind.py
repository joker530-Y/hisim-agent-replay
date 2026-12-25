from unittest import TestCase

from blind_report import CAPS, summarize, variability


class BlindTests(TestCase):
    def test_median_bound(self):
        v = variability([1, 1, 7], [2, 2, 2])
        self.assertEqual(v["floor"], 2)
        self.assertEqual(v["gpu_pair"], 4)
        self.assertGreaterEqual(v["fixed_first"], v["floor"])
        self.assertEqual(variability([2] * 3, [2] * 3)["floor"], 0)

    def test_variable_predictions_not_bounded(self):
        v = variability([0, 3, 6], [0, 3, 6])
        self.assertEqual(v["floor"], 2)
        self.assertEqual(v["paired"], 0)

    def test_missing_repeats(self):
        with self.assertRaises(ValueError):
            variability([1.0], [2.0])

    def test_thresholds_are_strict(self):
        rows = [
            {
                "requests": 4,
                "total": 20,
                "sim_pct": 0,
                "gpu_pct": 0,
                "weighted_request_error_pp": 0,
                "error_pp": 1.0 if cap == 49152 and rep == 1 else 0.0,
                "gpu_evicted": 0,
                "differences": [],
                "trial": f"A{rep}",
                "wave": i,
                "rep": rep,
                "order": "A",
                "cap": cap,
                "kind": "cold" if i == 1 else "hot" if i == 10 else "stream",
            }
            for cap in CAPS
            for rep in range(1, 4)
            for i in range(1, 11)
        ]
        summary, _ = summarize(
            rows,
            {
                "trials": ["A1", "A2", "A3"],
                "orders": ["A"],
                "threshold_pp": {"total": 0.5, "each": 1},
            },
        )
        self.assertTrue(summary["passed"])
        self.assertFalse(summary["stable"])
        self.assertEqual(summary["passed_trials"], ["A2", "A3"])
