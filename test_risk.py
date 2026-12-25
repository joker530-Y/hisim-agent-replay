import unittest

from calibration.jitter import BlockNoise
from risk_model import forecast, margin, posterior
from risk_report import interval_stats


class RiskTests(unittest.TestCase):
    def test_empirical_survival(self):
        pred = forecast([[4, 0], [2, 0], [0, 0]], 10, [4, 0], 0.90)
        self.assertEqual(pred["point"], 20)
        r = pred["risk"][0]
        self.assertAlmostEqual(r["loss"], 2 / 3)
        self.assertAlmostEqual(r["miss"], 1 / 3)
        self.assertEqual(r["expected"], 2)
        self.assertIsNone(pred["risk"][1]["loss"])

    def test_correlation(self):
        pred = forecast([[0, 10], [10, 0]], 20, [10, 10], 0.90)
        self.assertEqual((pred["lo"], pred["hi"]), (50, 50))

    def test_mc_prior_weight(self):
        for n in (1, 12, 50):
            rows = posterior("combined", [0], [[0]] * n, [[4], [4], [4]])
            pred = forecast(rows, 4, [4], 0.90)
            self.assertEqual(pred["point"], 100)
            self.assertEqual(pred["expected"], 75)
            self.assertEqual(pred["risk"][0]["loss"], 0.25)

    def test_outside_interval(self):
        self.assertEqual(interval_stats(20, 20, 21, 0.9), (1, 1, 1))
        self.assertAlmostEqual(interval_stats(19, 20, 21, 0.9)[2], 21)
        self.assertEqual(margin(list(range(60)), 0.90), 54)

    def test_seed(self):
        def draw(seed):
            rng = BlockNoise({"full": list(range(20))}, seed)
            return [rng.factor("full") for _ in range(16)]

        self.assertEqual(draw(101), draw(101))
        self.assertNotEqual(draw(101), draw(202))


if __name__ == "__main__":
    unittest.main()
