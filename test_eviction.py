from unittest import TestCase

from align_eviction import first, streams
from calibration.step_cost import predict
from holdout_run import schedule


class EvictionTests(TestCase):
    def test_id_alignment(self):
        def trace(rid, t, tag):
            rows = [{"rid": rid, "session": "session1", "turn": 1}]
            return streams(
                [
                    {"event": "arrival", "rid": rid, "t": t},
                    {
                        "event": "step",
                        "rids": [rid],
                        "shape": [[10, 0]],
                        "t": t + 1,
                        "refresh": 1,
                    },
                    {
                        "event": "evict",
                        "t": t + 2,
                        "tag": tag,
                        "size": 6,
                        "depth": 12,
                        "locks": 0,
                        "node": t,
                    },
                    {"event": "flush", "t": t + 3},
                    {"event": "arrival", "rid": rid, "t": t + 4},
                ],
                rows,
            )

        a = trace("a", 10, 100)
        b = trace("b", 20, 101)
        self.assertEqual(a["step"], b["step"])
        self.assertEqual(len(a["arrival"]), 1)
        self.assertEqual(first(a["evict"], b["evict"])["ordinal"], 1)
        self.assertIsNone(first(a["arrival"], b["arrival"]))

    def test_position_and_identity(self):
        x = [[1, 1, "a"]]
        y = [[2, 3, "a"]]
        self.assertIsNone(first(x, y))
        self.assertIsNotNone(first(x, y, True))
        self.assertEqual(first(x, [])["sim"], None)

    def test_paid_overhead_and_attention(self):
        model = {
            "base": 0.08,
            "slope": 0.000007,
            "minimum": 0.001,
            "tail": 0.02,
            "mixed": 0.002,
            "prefill_cost": 0.005,
            "decode": [0.016] * 4,
        }
        self.assertAlmostEqual(predict(model, [(2048, 0)], False), 0.075)
        a = predict(model, [(1536, 10000), (512, 0)], False)
        b = predict(model, [(512, 10000), (1536, 0)], False)
        self.assertGreater(a, b)
        self.assertAlmostEqual(predict(model, [(1, 5000)], True), 0.016)
        self.assertGreater(predict(model, [(1, 5000)], False), 0)

    def test_prefix_limits(self):
        self.assertEqual([x[1] for x in schedule()[:6]], list(range(6)))
        self.assertEqual(schedule()[:9][-1], ("hot", 7, False))
        self.assertEqual(sum(x[2] for x in schedule()[:9]), 1)

    def test_step_clock_compensates_small_errors_only(self):
        from calibration.step_cost import StepClock

        clock = StepClock()
        self.assertAlmostEqual(clock.delay(0, False, 0.100, 0.004), 0.096)
        self.assertAlmostEqual(clock.delay(0.106, False, 0.100, 0.004), 0.090)
        self.assertAlmostEqual(clock.delay(0.201, True, 0.018, 0.002), 0.016)
        self.assertAlmostEqual(clock.delay(1.0, True, 0.018, 0.002), 0.016)
