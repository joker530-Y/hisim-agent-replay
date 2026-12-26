import unittest
from random import Random

from tail_model import bands, chain, features, lcp, predict, prefixes, quantile95
from tail_score import metrics


class TestTail(unittest.TestCase):
    def test_chain(self):
        cuts = [(5, 18000, 12000), (6, 12000, 8500), (7, 8500, 3000), (8, 512, 0)]
        self.assertEqual(chain(3000, 16000, cuts, 4), 13000)
        self.assertEqual(chain(3000, 16000, cuts, 6), 5500)
        self.assertEqual(chain(3000, 16000, cuts, 7), 0)
        self.assertEqual(chain(3000, 16000, cuts[:1] + cuts[2:], 4), 5500)
        self.assertEqual(chain(13000, 10000, cuts, 0), 0)

    def test_prefix_index(self):
        rng = Random(700)
        ids = {
            i: [rng.randrange(2) for _ in range(rng.randrange(1, 16))]
            for i in range(60)
        }
        idx = prefixes(ids)
        for i, a in ids.items():
            for j, b in ids.items():
                if i != j:
                    self.assertEqual(idx[i].get(j, 0), lcp(a, b))

    def test_quantile(self):
        with self.assertRaises(ValueError):
            quantile95([0] * 18)
        self.assertEqual(quantile95(list(range(90))), 86)

    def test_shrinkage(self):
        rows = [
            {
                "r": {
                    "prompt": 20000,
                    "hits": n,
                    "event": int(n == 0),
                    "loss": 16000 - n,
                    "limit": 16000,
                    "digest": "x",
                }
            }
            for n in [0, 16000, 16000, 16000, 16000]
        ]
        x = features(rows)
        self.assertEqual(x["risk"]["r"]["bucket"], "rare")
        y = predict(x, {"rare": [1, 9]})
        self.assertTrue(0 < y["prob"]["r"] < 0.2)
        self.assertGreater(y["scale"], y["base"])
        self.assertGreater(y["point"], y["center"])
        rows[0]["r"]["digest"] = "mismatch"
        with self.assertRaises(ValueError):
            features(rows)

    def test_clip(self):
        y = {"n": 100, "point": 90, "center": 88, "scale": 40, "base": 20}
        intervals = bands(y, {"constant": 1, "adaptive": 1, "full": 1})
        self.assertEqual(intervals["full"], [90, 50, 100])
        self.assertEqual(intervals["constant"], [90, 89, 91])
        self.assertEqual(metrics([90, 89, 91], 89, 100)["covered"], 1)
        self.assertEqual(metrics([90, 89, 91], 88, 100)["score"], 42)
        with self.assertRaises(ValueError):
            metrics([90, 91, 92], 90, 100)
