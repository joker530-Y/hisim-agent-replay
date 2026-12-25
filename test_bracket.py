import unittest

from runtime_bracket import scale


class BracketTest(unittest.TestCase):
    def test_order_and_bounds(self):
        for raw in (0.78, 0.9, 1.0, 1.12, 1.25):
            fast, mid, slow = [scale(raw, i) for i in [-1, 0, 1]]
            self.assertTrue(0.78 <= fast < mid < slow <= 1.25)
            self.assertLessEqual(fast, min(1.0, raw))
            self.assertGreaterEqual(slow, max(1.0, raw))
            self.assertAlmostEqual(mid, (1 + raw) / 2)

    def test_invalid_worker(self):
        with self.assertRaises(ValueError):
            scale(1, 2)
