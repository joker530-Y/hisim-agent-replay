"""SGLang agentic-trace chat mode with optional dependencies between conversations."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from complex_replay import run, validate
from stress import call
from weka_data import dump


def parse(data, output=220):
    nodes = []
    for i, conv in enumerate(data["conversations"]):
        prev = None
        j = 0
        for turn in conv:
            delta = turn.get("messages")
            if not delta:
                continue
            if isinstance(delta, str):
                delta = [{"role": "user", "content": delta}]
            if not isinstance(delta, list) or any(
                not isinstance(m, dict) or not {"role", "content"} <= m.keys()
                for m in delta
            ):
                raise ValueError(("invalid message delta", i, j))
            spec = turn.get("x_replay", {})
            deps = [] if prev is None else [(prev, "end")]
            for field, when in [("after", "end"), ("after_start", "start")]:
                refs = spec.get(field, [])
                if not isinstance(refs, list):
                    raise TypeError(field)
                deps.extend((k, when) for k in refs)
            key = spec.get("id", f"{i}:{j}")
            n = spec.get("max_tokens", output)
            if type(n) is not int or n <= 0:
                raise ValueError("max_tokens")
            nodes.append(
                {
                    "session": i,
                    "turn": j + 1,
                    "id": key,
                    "wait": deps,
                    "gap": spec.get("delay_s", 0),
                    "messages": delta,
                    "output": n,
                }
            )
            prev = key
            j += 1
    validate(nodes)
    return nodes


async def chat(nodes, backend, limit):
    history = {}

    async def send(n):
        prior = history.setdefault(n["session"], [])
        messages = prior + n["messages"]
        result = await backend(messages, n["output"])
        reply = result["choices"][0]["message"]
        if reply.get("role") != "assistant" or not isinstance(
            reply.get("content"), str
        ):
            raise ValueError(("missing assistant reply", n["id"]))
        history[n["session"]] = messages + [reply]
        usage = result["usage"]
        return {
            "session": n["session"],
            "turn": n["turn"],
            "messages_sent": len(messages),
            "request_sha256": hashlib.sha256(dump(messages).encode()).hexdigest(),
            "prompt": usage["prompt_tokens"],
            "output": usage["completion_tokens"],
            "finish": result["choices"][0]["finish_reason"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ),
            "reply_chars": len(reply["content"]),
        }

    return await run(nodes, send, limit)


def replay_chat(nodes, port, limit=6):
    model = json.loads(call(port, "v1/models"))["data"][0]["id"]

    async def backend(messages, n):
        body = dump(
            {
                "model": model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": n,
                "stream": False,
            }
        ).encode()
        return json.loads(
            await asyncio.to_thread(call, port, "v1/chat/completions", body)
        )

    return asyncio.run(chat(nodes, backend, limit))


def check_official(path, output=220):
    import sys

    try:
        from sglang.benchmark.datasets.agentic_trace import AgenticTraceDataset
    except ModuleNotFoundError as exc:
        # Pinned registry imports unrelated MMMU after loading agentic_trace.
        loaded = sys.modules.get("sglang.benchmark.datasets.agentic_trace")
        if exc.name != "datasets" or loaded is None:
            raise
        AgenticTraceDataset = loaded.AgenticTraceDataset
        print(
            "Using loaded agentic_trace module without optional MMMU registry",
            loaded.__file__,
        )

    rows = AgenticTraceDataset(str(path), -1, output, 0, None).load(None)
    nodes = parse(json.loads(path.read_text(encoding="utf8")), output)
    actual = {}
    for n in nodes:
        actual.setdefault(n["session"], []).append(n["messages"])
    expected = [
        [
            ([{"role": "user", "content": d}] if isinstance(d, str) else d)
            for d in r.prompt
        ]
        for r in rows
    ]
    if list(actual.values()) != expected or any(r.output_len != output for r in rows):
        raise ValueError("agentic-trace loader mismatch")
    print("official loader parity", len(rows), len(nodes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--output", type=int, default=220)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-official", action="store_true")
    args = parser.parse_args()
    nodes = parse(json.loads(args.path.read_text(encoding="utf8")), args.output)
    if args.check_official:
        check_official(args.path, args.output)
    if args.port:
        if not args.out:
            parser.error("--out required for replay")
        args.out.write_text(
            json.dumps(replay_chat(nodes, args.port, args.limit), indent=2)
        )
    else:
        print(len(nodes), "requests validated")
