import asyncio
import json
import unittest
from pathlib import Path

from blind_trial import CAPS
from complex_agentic import chat, parse
from complex_replay import check_times, compile_weka, run, validate
from complex_score import overlap, paired, summarize
from matrix_trial import POLICIES


def req(t=0, dt=1, h=1):
    return {
        "type": "s",
        "t": t,
        "api_time": dt,
        "in": 128,
        "out": 2,
        "hash_ids": [h, 2],
    }


def child(t, duration, items):
    return {
        "type": "subagent",
        "t": t,
        "duration_ms": 1000 * duration,
        "requests": items,
    }


def trace(items, key="x"):
    return {"id": key, "hash_id_scope": "local", "block_size": 64, "requests": items}


def turns(*items):
    return {"conversations": [[{"messages": "hello", "x_replay": i} for i in items]]}


class TestGraph(unittest.TestCase):
    def test_hash_scope(self):
        a, b, c, d = compile_weka(
            [trace([req(), req(1), req(2, h=3)]), trace([req()], "y")], width=5
        )
        self.assertEqual(a["input_ids"], b["input_ids"])
        self.assertNotEqual(a["input_ids"][0], c["input_ids"][0])
        self.assertNotEqual(a["input_ids"][0], d["input_ids"][0])
        self.assertEqual(len(a["input_ids"]), 10)

    def test_reject_loss(self):
        with self.assertRaisesRegex(ValueError, "context exceeded"):
            compile_weka([trace([req()])], context=128)
        with self.assertRaises(ValueError):
            compile_weka([trace([req(3), req(2)])])

    def test_bad_graph(self):
        for data in (
            turns({"id": "a"}, {"id": "a"}),
            turns({"id": "a", "after": ["b"]}, {"id": "b"}),
            turns({"after_start": ["bad"]}),
            turns({"delay_s": -1}),
            turns({"delay_s": float("nan")}),
            turns(),
        ):
            with self.assertRaises(ValueError):
                parse(data)

    def test_nested(self):
        ns = compile_weka(
            [trace([req(), child(2, 5, [child(3, 3, [req(3)])]), req(9)])]
        )
        self.assertEqual([n["gap"] for n in ns], [0, 1, 1, 0, 2, 1, 2])
        self.assertIn(("x:1-join", "end"), ns[-1]["wait"])

    def test_missing_finish(self):
        nodes = parse(turns({}, {}))
        with self.assertRaises(ValueError):
            check_times(
                nodes,
                [{"id": n["id"], "ready": 0, "start": 0, "end": 1} for n in nodes],
                2,
            )

    def test_long(self):
        nodes = parse(turns(*[{} for _ in range(500)]))

        async def send(n):
            return {}

        res = asyncio.run(run(nodes, send, 1))
        self.assertEqual(len(res["timeline"]), 500)
        self.assertEqual(res["peak"], 1)

    def test_overlap_barrier(self):
        ns = compile_weka([trace([req(0, 4), req(1, 1), req(3), req(5)])], scale=0)
        self.assertIn(("x:0", "end"), ns[3]["wait"])

        async def send(n):
            await asyncio.sleep(0.02 if n["turn"] == 1 else 0.001)
            return {"session": n["session"]}

        res = asyncio.run(run(ns, send, 2))
        a, _b, c, d = res["timeline"]
        self.assertGreater(a["end"], c["start"])
        self.assertGreaterEqual(d["start"], a["end"])
        self.assertEqual(overlap(res["timeline"]), (2, 0))

    def test_sibling_fork_join(self):
        ns = compile_weka(
            [
                trace(
                    [req(), child(1, 5, [req(1, 5)]), child(2, 3, [req(2, 3)]), req(7)]
                )
            ],
            scale=0,
        )

        async def send(n):
            await asyncio.sleep(0.005)
            return {"session": n["session"]}

        res = asyncio.run(run(ns, send, 2))
        a, b, c, d = [r for r in res["timeline"] if "session" in r]
        self.assertEqual(overlap([a, b, c, d]), (0, 1))
        self.assertGreaterEqual(min(b["start"], c["start"]), a["end"])
        self.assertGreaterEqual(d["start"], max(b["end"], c["end"]))

    def test_rpc_failure(self):
        seen = []

        async def send(n):
            seen.append(n["id"])
            raise RuntimeError("abort")

        with self.assertRaises(ExceptionGroup):
            asyncio.run(run(parse(turns({}, {})), send))
        self.assertEqual(seen, ["0:0"])

    def test_official(self):
        calls = []

        async def backend(messages, n):
            calls.append(messages)
            await asyncio.sleep(0.005)
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": messages[-1]["content"] + " OK",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }

        nodes = parse(json.loads(Path("complex_example.json").read_text()))
        res = asyncio.run(chat(nodes, backend, 2))
        self.assertEqual(res["peak"], 2)
        self.assertEqual(len(calls[-1]), 4)
        self.assertEqual(calls[-1][-2]["content"], calls[0][-1]["content"] + " OK")
        self.assertEqual(calls[-2][-2]["content"], "Describe a cache hit. OK")
        self.assertEqual([n["output"] for n in nodes], [220] * 5)

    def test_standard(self):
        data = {
            "metadata": {},
            "conversations": [
                [
                    {"messages": []},
                    {
                        "messages": [{"role": "user", "content": "example"}],
                        "prompt_tokens": 777,
                    },
                    {"messages": "again"},
                ]
            ],
        }
        nodes = parse(data)
        validate(nodes)
        self.assertEqual(nodes[1]["wait"], [("0:0", "end")])

    def test_cancellation(self):
        def record(hits):
            return {
                "rows": [
                    {
                        "id": str(i),
                        "session": "x",
                        "turn": i,
                        "prompt": 100,
                        "output": 3,
                        "hits": h,
                        "digest": "xyz",
                        "arrival": i,
                        "first_step": i,
                        "start": 0,
                    }
                    for i, h in enumerate(hits)
                ],
                "evicted": 0,
            }

        r, _ = paired(1, "lru", 49152, record([10, 20]), record([20, 10]))
        self.assertEqual(r["error_pp"], 0)
        self.assertEqual(r["uncancelled_pp"], 10)

    def test_grid(self):
        rows = [
            {
                "rep": r,
                "policy": p,
                "cap": c,
                "sim_pct": 10,
                "gpu_pct": 10 + r,
                "error_pp": r,
                "mismatches": 1,
                "requests": 2,
                "uncancelled_pp": r,
            }
            for r in range(1, 4)
            for p in POLICIES
            for c in CAPS
        ]
        self.assertEqual(summarize(rows)["mean_pp"], 2)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
