import unittest

from visibility_freeze import choose
from visibility_model import (
    forecast,
    middle,
    progress,
    project,
    propagate,
    survival,
    topology,
)
from visibility_score import floor, measure, report


class TestVisibility(unittest.TestCase):
    def test_boundaries(self):
        pieces = [[0, 0.2, 0, 2048], [0.2, 0.3, 2048, 4096], [0.3, 0.5, 4096, 4303]]
        self.assertEqual(progress(pieces, 0.199), 0)
        self.assertEqual(progress(pieces, 0.2), 2048)
        self.assertEqual(progress(pieces, 0.35), 4096)
        self.assertEqual(progress(pieces, 0.35, False), 0)
        self.assertEqual(progress(pieces, 0.51), 4303)

    def test_partial_chunk(self):
        rows = {
            "a": {
                "match": 0,
                "end": 1,
                "event": 1,
                "pieces": [[0, 0.1, 0, 2048], [0.1, 0.25, 2048, 4096]],
            },
            "b": {
                "match": 0.15,
                "start": 0.08,
                "hits": 2500,
                "prompt": 2900,
                "event": 3,
            },
        }
        eligible = {"peers": {"a": 2500}, "keep": 0}
        eta = {"a": {"match": 0}, "b": {"match": 0.15}}
        self.assertEqual(project("b", eligible, rows, eta, True)[0], 2048)
        self.assertEqual(project("b", eligible, rows, eta, False)[0], 0)
        rows["a"]["event"] = 5
        self.assertEqual(project("b", eligible, rows, eta, True)[0], 2500)

    def test_resume(self):
        def r(k):
            return {"id": k, "input_ids": [1, 2, k], "session": "main", "wait": []}

        nodes = [
            r("p"),
            {"id": "x-join", "gate": "join", "session": "main", "wait": []},
            r("overlap"),
            dict(r("return"), wait=[["x-join", "end"]]),
        ]
        edges = topology(nodes)
        self.assertFalse(edges["overlap"]["resume"])
        self.assertTrue(edges["return"]["resume"])
        self.assertEqual(edges["return"]["keep"], 2)

    def test_bounded_restore(self):
        rows = {"p": {"match": 0}, "x": {"match": 1.0, "hits": 156, "prompt": 6000}}
        edge = {"tag": 1, "keep": 4612, "prev": "p"}
        ev = {
            1: [
                (0.2, 9999, 4612),
                (0.85, 4612, 2564),
                (0.9, 2564, 516),
                (0.92, 516, 156),
                (0.95, 888, 666),
            ],
            2: [(0.99, 1000, 156)],
        }
        eta = {"p": {"match": 0}, "x": {"match": 0.8}}
        self.assertEqual(survival("x", edge, rows, ev, eta)[0], 4612)
        eta["x"]["match"] = 1.2
        self.assertEqual(survival("x", edge, rows, ev, eta)[0], 156)

    def test_critical_path(self):
        a = {"id": "a", "gap": 0, "wait": []}
        b = {"id": "b", "gap": 1, "wait": []}
        j = {
            "id": "j",
            "gate": "join",
            "gap": 0.5,
            "wait": [["a", "end"], ["b", "end"]],
        }
        traces = [
            (
                {
                    "a": {"ready": 0, "start": 0, "match": 0.1, "end": 1},
                    "b": {"ready": 1, "start": 1, "match": 1, "end": x},
                    "j": {"ready": 3, "start": 3, "end": 3},
                },
                {},
            )
            for x in [2, 3, 8]
        ]
        self.assertEqual(propagate([j, a, b], traces)["j"]["start"], 3.5)

    def test_weighting(self):
        self.assertEqual(middle([1, 500, 5], [1, 1, 1]), 5)
        self.assertEqual(middle([1, 500, 5], [1, 3, 1]), 500)
        with self.assertRaises(ValueError):
            middle([], [])

    def test_grid_params(self):
        data = {
            "a": {
                "previous_prefix": 1,
                "resume": True,
                "eta": 0,
                "cases": [
                    {
                        "hits": v,
                        "chunk": v,
                        "atomic": 0,
                        "lag": v / 5,
                        "peers": [],
                        "start": v / 5,
                        "survivor": v,
                    }
                    for v in [1, 2, 3]
                ],
            }
        }
        actual = {"a": {"prompt": 6, "hits": 1}}
        params, _ = choose({"cell": data}, {"cell": [actual] * 3})
        self.assertIn(params["joint"], [1, 3, 6])
        self.assertEqual(forecast(data, parent=True, **params)["a"]["survival"], 1.0)

    def test_stability(self):
        ts = [
            {"a": {"prompt": 50, "hits": h}, "b": {"prompt": 50, "hits": 10 - h}}
            for h in (1, 4, 7)
        ]
        v = floor(ts)
        self.assertEqual(v["total_min"], 0)
        self.assertEqual(v["request_min"], 4)
        self.assertEqual(v["pair_request"], 8)
        self.assertEqual(report([measure({"a": 3, "b": 7}, ts[0])])["joint_pass"], 0)
        with self.assertRaises(ValueError):
            measure({"a": 1}, ts[0])


class TestLimits(unittest.TestCase):
    def test_bound(self):
        from visibility_audit import upper_bound

        for n, vals in [
            (1000, [100, 110, 200]),
            (500, [0, 25, 81]),
            (999, [30, 31, 40]),
            (150, [5, 5, 5]),
        ]:
            best = max(
                sum(100 * abs(v - t) / n <= 0.5 for v in vals) for t in range(n + 1)
            )
            self.assertEqual(best, upper_bound(vals, n, 0.5))

    def test_budget(self):
        from visibility_model import budget

        center = [75, 80, 60]
        samples = [[75, 80, 0], [10, 80, 60], [75, 0, 60]]
        plan = budget(center, samples)
        self.assertEqual(sum(plan), 150)
        for i, v in enumerate(plan):
            self.assertTrue(
                min(x[i] for x in samples) <= v <= max(x[i] for x in samples)
            )
