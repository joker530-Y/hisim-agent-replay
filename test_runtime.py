import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from calibration import jitter
from runtime_clock import activate, ratio
from runtime_export import first_flush
from runtime_probe import base, calibrate, telemetry
from runtime_report import cohort


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.model = {
            "prefill_cost": 0.002,
            "decode_cost": 0.001,
            "minimum": 0.001,
            "tail": 0.01,
            "mixed": 0,
            "base": 0.07,
            "slope": 0.000006,
            "decode": [0.02] * 4,
        }
        self.sensors = {"clock_mhz": 2400, "clock_mad": 0}
        self.obs = []
        for shape in [[(2048, c)] for c in (0, 9000, 20000)] + [
            [(1, 10000)] * i for i in range(1, 5)
        ]:
            self.obs.extend([(shape, base(self.model, shape) * 1.1)] * 16)

    def test_phase_context(self):
        state = {"prefill": [0.9, 1, 1.1], "decode": [1, 1.1, 1.2, 1.3]}
        self.assertAlmostEqual(ratio(state, [(2048, 0)], False), 0.9)
        self.assertAlmostEqual(ratio(state, [(1024, 0), (1024, 16384)], False), 0.95)
        self.assertAlmostEqual(ratio(state, [(2048, 28000)], False), 1.1)
        self.assertEqual(ratio(state, [(1, 6000)] * 3, True), 1.2)

    def test_probe_robustness(self):
        one = calibrate(self.model, self.obs, self.sensors, {"tail": [1, 1.1]})
        self.assertAlmostEqual(one["noise_mean"]["tail"], 1.05)
        other = calibrate(
            self.model, [*self.obs, ([(2048, 0)], 100.0)], self.sensors, {}
        )
        self.assertLess(abs(one["prefill"][0] - other["prefill"][0]), 0.005)
        self.assertTrue(all(1 < v < 1.1 for v in one["prefill"] + one["decode"]))
        with self.assertRaises(ValueError):
            calibrate(self.model, self.obs[:5], self.sensors, {})

    def test_telemetry(self):
        s = telemetry(
            ["bad", "1800,8000,65,66,90", "2400,8000,70,69,70", "2700,8000,77,70,80"]
        )
        self.assertEqual(s["clock_mad"], 300)
        self.assertLess(calibrate(self.model, self.obs, s, {})["gate"], 1)
        with self.assertRaises(ValueError):
            telemetry(["420,810,4,40,10"])

    def test_reload_between_orders(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "state"
            f = Path(temp) / "profile"
            f.write_text("{}")
            module = SimpleNamespace(predict=lambda *_: 0.019)
            with (
                patch.dict("sys.modules", {"jitter": jitter}),
                patch.dict(
                    "os.environ",
                    {
                        "RUNTIME_CALIBRATION": str(p),
                        "MC_SEED": "11",
                        "SERVICE_PROFILE": str(f),
                    },
                ),
            ):
                activate(module)
                with patch(
                    "runtime_clock.time.monotonic", side_effect=[10.0, 10.1, 30.0]
                ):
                    for i, expected in enumerate([0.019, 0.019, 0.021]):
                        p.write_text(
                            json.dumps(
                                {
                                    "id": i,
                                    "decode": [1 if i == 0 else 1.1] * 4,
                                    "noise_mean": {},
                                }
                            )
                        )
                        self.assertAlmostEqual(
                            module.predict(self.model, [(1, 0)], True), expected
                        )

    def test_boundary(self):
        self.assertEqual(
            [cohort(i) for i in range(1, 11)], [1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
        )
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "events"
            p.write_text('{"event":"step","t":1}\n{"event":"flush","t":2}\n')
            self.assertEqual(first_flush(p), 2)
