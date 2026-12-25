import unittest

from weighted_chunks import align


class ChunkTest(unittest.TestCase):
    def test_integral_boundary_and_clipping(self):
        raw = {"X": {"point": 10, "lower": 1, "upper": 98}}
        self.assertEqual(
            align(raw, {"X": 204800}, 2048, 1)["X"],
            {"point": 10, "lower": 0, "upper": 99},
        )
        self.assertEqual(
            align(raw, {"X": 204800}, 2048, 1.1)["X"],
            {"point": 10, "lower": 0, "upper": 100},
        )
        self.assertEqual(raw["X"]["lower"], 1)
        with self.assertRaises(ValueError):
            align(raw, {"X": 204800}, 0, 1)
