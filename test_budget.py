from unittest import TestCase

from budget_predict import predict, timing
from budget_study import distribution, score


class BudgetTest(TestCase):
    def test_paired_draws_and_minmax(self):
        draws = {
            i: {"rates": {"A-1": h, "B-1": 100 - h}}
            for i, h in enumerate([8, 3, 10, 90, 90], 1)
        }
        p = predict(draws, [1, 2, 3])
        self.assertEqual(p["A-1"], {"point": 8, "lower": 3, "upper": 10})
        self.assertEqual(p["B-1"], {"point": 92, "lower": 90, "upper": 97})
        self.assertEqual(predict(draws, list(draws))["A-1"]["point"], 10)

    def test_inclusive_coverage_and_strict_error(self):
        forecasts = {"A-1": {"point": 2, "lower": 1, "upper": 3}}
        outcome, _ = score(forecasts, {"A4": {"A-1": 1}})
        self.assertEqual(outcome["covered"], 1)
        self.assertFalse(outcome["passed"])
        forecasts = {str(i): {"point": 1, "lower": 1, "upper": 1} for i in range(10)}
        outcome, _ = score(forecasts, {"A4": {str(i): int(i != 5) for i in range(10)}})
        self.assertEqual(outcome["coverage"], 0.90)
        self.assertTrue(outcome["passed"])
        self.assertEqual(distribution([outcome])["pass_rate"], 1)

    def test_parallel_timing_includes_stagger(self):
        draws = {
            1: {"start": 4, "end": 12, "work": 8},
            2: {"start": 6, "end": 13, "work": 7},
            3: {"start": 5, "end": 10, "work": 5},
            4: {"start": 12, "end": 22, "work": 10},
        }
        self.assertEqual(timing(draws, 3), {"elapsed_s": 9, "worker_s": 20})
        self.assertEqual(timing(draws, 4), {"elapsed_s": 18, "worker_s": 30})
