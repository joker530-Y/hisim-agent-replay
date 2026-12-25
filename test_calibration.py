import json
import unittest

from audit4060 import audit
from fit4060 import phase, samples


class TimingTests(unittest.TestCase):
    def test_no_idle_or_test_contamination(self):
        steps = [
            {"event": "step", "rids": [r], "start": t, "shape": [[1, t]]}
            for r, t in [
                ("a", 1),
                ("a", 2),
                ("b", 20),
                ("b", 21),
                ("test", 23),
                ("test", 24),
            ]
        ]
        self.assertEqual(
            list(samples(map(json.dumps, steps), {"a", "b"})),
            [([[1, 1]], 1), ([[1, 20]], 1)],
        )

    def test_mixed_step(self):
        self.assertEqual(phase([[1, 90], [256, 0]]), "prefill")
        self.assertEqual(phase([[1, 90], [1, 40]]), "decode")

    def test_trace_evidence(self):
        row = {
            "session": "a",
            "turn": 1,
            "start": 0,
            "gap": 0,
            "end": 1,
            "rid": "r",
            "hits": 4,
            "prompt": 9,
            "retractions": 0,
        }
        data = {"rows": [row], "evicted": 2}
        events = [
            {"event": "arrival", "t": 10, "rid": "r"},
            {"event": "match", "t": 11, "rid": "r", "tag": 1, "hit": 6},
            {"event": "evict", "t": 12, "tag": 1, "depth": 6, "size": 2, "locks": 0},
            {
                "event": "match",
                "t": 13,
                "rid": None,
                "tag": 1,
                "requested": 9,
                "hit": 4,
            },
            {"event": "match", "t": 14, "rid": "r", "tag": 1, "hit": 4},
            {"event": "step", "t": 15, "rids": ["r"]},
            {"event": "arrival", "t": 16, "rid": "next"},
            {"event": "evict", "t": 17, "tag": 1, "depth": 4, "size": 4, "locks": 0},
        ]
        (e,) = audit(data, events)
        self.assertEqual(
            (e["first_hit"], e["final_hit"], e["depth_after"], e["last_touch"]),
            (6, 4, 4, 3),
        )
        for invalid in (dict(data, evicted=3), dict(data, rows=[dict(row, hits=0)])):
            with self.assertRaises(ValueError):
                audit(invalid, events)
        events[2]["locks"] = 1
        with self.assertRaises(ValueError):
            audit(data, events)


if __name__ == "__main__":
    unittest.main()
