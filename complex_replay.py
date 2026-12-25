"""Event-driven closed loop. Edges wait for dispatch or successful completion."""

import asyncio
import hashlib
import json
import math
import time
from graphlib import TopologicalSorter
from pathlib import Path

from stress import call
from weka_data import dump, select


def validate(nodes):
    by = {n["id"]: n for n in nodes}
    if (
        len(by) != len(nodes)
        or not by
        or any(not isinstance(k, str) or not k for k in by)
    ):
        raise ValueError("empty or duplicate IDs")
    graph = TopologicalSorter()
    for n in nodes:
        deps = []
        for k, when in n["wait"]:
            if k not in by or when not in ("end", "start"):
                raise ValueError((k, when))
            deps.append(k)
        if not 0 <= n["gap"] < math.inf:
            raise ValueError("invalid delay")
        graph.add(n["id"], *deps)
    tuple(graph.static_order())


async def run(nodes, send, limit=6):
    validate(nodes)
    if limit < 1:
        raise ValueError("invalid client limit")
    sem = asyncio.Semaphore(limit)
    signals = {(n["id"], s): asyncio.Event() for n in nodes for s in ("start", "end")}
    rows = {}
    zero = time.monotonic()

    def clock():
        return time.monotonic() - zero

    async def job(n):
        k = n["id"]
        for edge in n["wait"]:
            await signals[tuple(edge)].wait()
        ready = max((rows[a][b] for a, b in n["wait"]), default=0) + n["gap"]
        while ready > clock():
            await asyncio.sleep(ready - clock())
        row = rows[k] = {"id": k, "ready": ready}

        def start():
            row["start"] = clock()
            signals[k, "start"].set()

        if n.get("gate"):
            start()
        else:
            async with sem:
                start()
                res = await send(n)
                row.update(res)
        row["end"] = clock()
        signals[k, "end"].set()

    async with asyncio.TaskGroup() as group:
        for n in nodes:
            group.create_task(job(n))
    result = [rows[n["id"]] for n in nodes]
    return {
        "timeline": result,
        "elapsed": clock(),
        "peak": check_times(nodes, result, limit),
    }


def check_times(nodes, rows, limit):
    by = {r["id"]: r for r in rows}
    if len(by) != len(rows) or [r["id"] for r in rows] != [n["id"] for n in nodes]:
        raise ValueError("missing or reordered logical ID")
    events = []
    for n, r in zip(nodes, rows, strict=True):
        bound = max((by[a][b] for a, b in n["wait"]), default=0) + n["gap"]
        if not bound <= r["start"] <= r["end"] or r["ready"] != bound:
            raise ValueError(("causal violation", r))
        if not n.get("gate"):
            events.extend([(r["start"], 1), (r["end"], -1)])
    active = peak = 0
    for _, d in sorted(events):
        active += d
        peak = max(active, peak)
    if not 1 <= peak <= limit:
        raise ValueError("invalid concurrency")
    return peak


def compile_weka(
    roots, *, width=None, output_divisor=1, scale=1.0, gap_cap=None, context=32768
):
    """Infer a partial order within each parent. No edge across unrelated roots."""
    nodes = []
    blocks = {}
    slots = {}
    if output_divisor < 1 or scale < 0 or (width is not None and width < 1):
        raise ValueError("invalid scale")

    def delay(t):
        if t < -1e-6:
            raise ValueError("negative gap")
        gap = max(0, t) * scale
        return gap if gap_cap is None else min(gap, gap_cap)

    def visit(x, sid, items, origin, fork):
        active = []
        anchor = origin
        turn = 0
        slot = slots.setdefault(sid, len(slots))
        frontier = [] if fork is None else [(fork, "end")]
        last_start = origin
        for i, r in enumerate(items):
            t = r["t"]
            if t < last_start:
                raise ValueError(("nonchronological", sid, i))
            last_start = t
            key = f"{sid}:{i}"
            done = [(a, b) for a, b in active if b <= t + 1e-7]
            active = [(a, b) for a, b in active if b > t + 1e-7]
            wait = frontier + [(a, "end") for a, b in done]
            # The last dispatch carries prior prerequisites transitively.
            base = max([anchor] + [b for _, b in done])
            node = {
                "id": key,
                "wait": wait,
                "gap": delay(t - base),
                "source_s": t,
                "session": sid,
            }
            anchor = t
            if r["type"] == "subagent":
                child = f"{sid}/{i}"
                nodes.append(dict(node, gate="fork", child=child))
                ends, actual = visit(x, child, r["requests"], t, key)
                end = max(actual, t + r["duration_ms"] / 1000)
                finish = key + "-join"
                nodes.append(
                    {
                        "id": finish,
                        "wait": [(a, "end") for a in ends] or [(key, "end")],
                        "gap": delay(end - actual),
                        "gate": "join",
                        "child": child,
                        "session": sid,
                    }
                )
                active.append((finish, end))
            else:
                if (
                    r["type"] not in ("n", "s")
                    or r["in"] != len(r["hash_ids"]) * x["block_size"]
                    or min(r["in"], r["out"]) <= 0
                    or r["api_time"] < 0
                ):
                    raise ValueError(key)
                size = width or x["block_size"]
                out = math.ceil(r["out"] / output_divisor)
                ids = []
                for h in r["hash_ids"]:
                    token = (x["id"], h)
                    if token not in blocks:
                        if len(blocks) >= 150000:
                            raise ValueError("vocabulary exhausted")
                        blocks[token] = [
                            100 + len(blocks),
                            *hashlib.shake_256(str(token).encode()).digest(size - 1),
                        ]
                    ids.extend(blocks[token])
                if len(ids) + out > context:
                    raise ValueError(("context exceeded", key, len(ids), out))
                turn += 1
                nodes.append(
                    dict(
                        node,
                        turn=turn,
                        priority=slot % 4,
                        original_in=r["in"],
                        original_out=r["out"],
                        output=out,
                        source_duration=r["api_time"],
                        input_ids=ids,
                    )
                )
                active.append((key, t + r["api_time"]))
            frontier = [(key, "start")]
        return [a for a, _ in active], max([origin] + [b for a, b in active])

    for x in roots:
        if x["hash_id_scope"] != "local":
            raise ValueError("expected local hash IDs")
        visit(x, x["id"], x["requests"], 0, None)
    validate(nodes)
    return nodes


def encoded(nodes):
    data = {}
    for n in nodes:
        if n.get("gate"):
            continue
        body = dump(
            {
                "input_ids": n["input_ids"],
                "sampling_params": {
                    "temperature": 0,
                    "ignore_eos": True,
                    "max_new_tokens": n["output"],
                },
                "stream": False,
                "priority": n["priority"],
            }
        ).encode()
        data[n["id"]] = (body, hashlib.sha256(body).hexdigest())
    return data


def generate(port, n, data):
    body, sha = data[n["id"]]
    m = json.loads(call(port, "generate", body))["meta_info"]
    size = len(n["input_ids"])
    if (m["finish_reason"]["type"], m["prompt_tokens"], m["completion_tokens"]) != (
        "length",
        size,
        n["output"],
    ) or not 0 <= m["cached_tokens"] <= size:
        raise ValueError((n["id"], m))
    return {
        "session": n["session"],
        "turn": n["turn"],
        "digest": sha,
        "prompt": size,
        "output": n["output"],
        "rid": m["id"],
        "hits": m["cached_tokens"],
        "retractions": m.get("num_retractions", 0),
        "queue": m.get("queue_time"),
    }


def replay(nodes, port, limit=6):
    data = encoded(nodes)
    return asyncio.run(
        run(nodes, lambda n: asyncio.to_thread(generate, port, n, data), limit)
    )


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument("--output-divisor", type=int, default=1)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--gap-cap", type=float)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    nodes = compile_weka(
        list(map(select, args.roots)),
        width=args.width,
        output_divisor=args.output_divisor,
        scale=args.scale,
        gap_cap=args.gap_cap,
    )
    args.out.write_text(dump(replay(nodes, args.port, args.limit)))


if __name__ == "__main__":
    main()
