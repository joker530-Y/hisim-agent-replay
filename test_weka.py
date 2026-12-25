import io
import json
import unittest

from replay_weka import make_tokens, replay
from weka_data import normalize


def sample():
    def req(t, ids):
        return dict(
            t=t, type="s", api_time=1, hash_ids=ids, **{"in": 4 * len(ids), "out": 2}
        )

    return dict(
        id="root",
        block_size=4,
        requests=[req(0, [1, 2]), req(3, [1, 3]), req(5, [1, 3, 5])],
    )


class TestWeka(unittest.TestCase):
    def test_isolated_branch_does_not_wait_for_parent(self):
        trace = sample()
        for req in trace["requests"]:
            req["t"] += 252.399
        gaps = []

        def send(ids, length, gap):
            gaps.append(gap)
            return dict(input_length=len(ids), output_length=length, created_time=0,
                        last_event_time=1, final_device_hit_len=0, rid=str(len(gaps)))

        result = replay(trace, send, io.StringIO())
        self.assertEqual(gaps, [0, 2, 1])
        self.assertEqual(result["origin_s"], 252.399)
        self.assertAlmostEqual(result["source_end_s"], 6)

    def test_dependency_and_timing(self):
        buf = io.StringIO()
        times = iter([4, 2, 3])

        def send(ids, length, gap):
            # A later request cannot be dispatched before the last result is recorded.
            n = len(buf.getvalue().splitlines())
            self.assertEqual(gap, [0, 2, 1][n])
            return dict(
                input_length=len(ids),
                output_length=length,
                created_time=0,
                last_event_time=next(times),
                final_device_hit_len=[0, 4, 8][n],
                rid=str(n),
            )

        summary = replay(sample(), send, buf)
        self.assertEqual(
            [json.loads(x)["sim_start_s"] for x in buf.getvalue().splitlines()],
            [0, 6, 9],
        )
        self.assertEqual(summary["hit_ratio"], 12 / 28)
        self.assertEqual(summary["sim_end_s"], 12)

    def test_block_mapping(self):
        a, b, c = make_tokens(sample())
        self.assertEqual(a[:4], b[:4])
        self.assertNotEqual(a[4], b[4])
        self.assertEqual(b, c[:8])
        self.assertEqual([a, b, c], list(make_tokens(sample())))

    def test_nested_and_overlap(self):
        trace = sample()
        trace["requests"][1]["t"] = 0.3
        trace["requests"].append(
            dict(t=3, type="subagent", requests=sample()["requests"])
        )
        sessions, events = normalize(trace)
        self.assertEqual(sessions[0]["parent"], "root")
        self.assertEqual(events[1]["overlap_s"], 0.7)
        self.assertIsNone(events[1]["tool_gap_s"])
        self.assertEqual(len(events), 7)
        with self.assertRaises(ValueError):
            replay(trace, None, None)

    def test_missing_blocks(self):
        trace = sample()
        trace["requests"][0]["hash_ids"].pop()
        with self.assertRaises(ValueError):
            normalize(trace)

    def test_reject_truncation(self):
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            replay(
                sample(),
                lambda *a: dict(input_length=7, output_length=2),
                io.StringIO(),
            )

    def test_stop_on_failure(self):
        calls = []

        def fail(*args):
            calls.append(args)
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            replay(sample(), fail, io.StringIO())
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
