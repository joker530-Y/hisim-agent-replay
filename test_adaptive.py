from itertools import permutations
from unittest import TestCase

from adaptive import allocate, forecast, peaks, predict, schedule
from adaptive_bag import aggregate
from budget_predict import predict as fixed


def column(order, value):
    return [{order + "-1": x} for x in (0, 0, value)]


def joint(pairs):
    return [{"Z-1": x, "Z-2": y} for x, y in pairs]


class AdaptiveTest(TestCase):
    def test_subagging_changes_only_joint_points(self):
        data = joint([(10, 12)] * 4 + [(2, 30)])
        groups = [[1], [1]]
        points, _ = aggregate(data, groups)
        # Six of the ten triples contain the minority state.
        self.assertAlmostEqual(points["Z-2"]["point"], 22.8)
        self.assertEqual(points["Z-2"]["upper"], 30)
        self.assertEqual(points["Z-2"]["lower"], 12)
        self.assertEqual(aggregate(data[::-1], groups)[0], points)
        self.assertEqual(aggregate(data, [[1], [2]]), forecast(data, [[1], [2]]))

    def test_early_stop_and_boundary(self):
        self.assertEqual(schedule({"A": column("A", 1), "B": column("B", 0)}), [])
        self.assertEqual(
            schedule({"A": column("A", 1.01), "B": column("B", 0)}), ["A04", "A05"]
        )

    def test_scheduling(self):
        for a, b in ((0, 0), (3, 1), (2, 4), (4, 4), (1, 12)):
            pilot = {"B": column("B", b), "A": column("A", a)}
            jobs = schedule(pilot)
            self.assertEqual(len(jobs), len(set(jobs)))
            self.assertLessEqual(len(jobs), 3)
            self.assertLessEqual(max(allocate(pilot).count(k) for k in pilot), 2)
            self.assertEqual(jobs, schedule(dict(reversed(list(pilot.items())))))
        self.assertEqual(
            schedule({"A": column("A", 3), "B": column("B", 4)}), ["B04", "B05", "A04"]
        )
        with self.assertRaises(ValueError):
            allocate({"A": column("A", 1)[:2]})

    def test_peaks(self):
        self.assertEqual(peaks([1, 7, 3, 7, 5]), [0, 0, 0, 0, 0])
        self.assertEqual(peaks([1, 7, 3, 7, 5.5]), [0, 1, 0, 1, 1])

    def test_joint_states(self):
        data = joint([(20, 10), (20, 10), (4, 25)])
        for sample in permutations(data):
            points, log = forecast(sample, [[1], [1]])
            self.assertEqual([v["point"] for v in points.values()], [4, 25])
            self.assertEqual(log[0]["sizes"], [1, 2])
            self.assertEqual(points["Z-1"]["upper"], 20)
            self.assertEqual(points["Z-2"]["lower"], 10)

    def test_rare_outlier_and_no_repeat(self):
        for pairs, groups in [
            ([(8, 9)] * 4 + [(2, 30)], [[1], [1]]),
            ([(8, 9)] * 2 + [(2, 30)], [[1], [2]]),
            ([(8, 9)] * 2 + [(8, 30)], [[1], [1]]),
        ]:
            points, _ = forecast(joint(pairs), groups)
            self.assertEqual([v["point"] for v in points.values()], [8, 9])

    def test_three_states_and_intervals(self):
        data = joint([(10, 12), (2, 23), (2, 13), (10, 12), (2, 23)])
        for n in (3, 4, 5):
            samples = {"Z": data[:n]}
            groups = {"Z": [[1], [1]]}
            baseline, _ = predict(samples, groups, False)
            full, _ = predict(samples, groups)
            self.assertEqual(
                baseline,
                fixed({i: {"rates": r} for i, r in enumerate(data)}, list(range(n))),
            )
            for k, p in full.items():
                for field in ("lower", "upper"):
                    self.assertEqual(p[field], baseline[k][field])
                self.assertLessEqual(p["lower"], p["point"])
                self.assertLessEqual(p["point"], p["upper"])
