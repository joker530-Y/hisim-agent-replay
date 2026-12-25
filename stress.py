"""Concurrent closed-loop replay. Each worker owns one independent Weka branch."""

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from replay_weka import make_tokens
from weka_data import REV, dump, normalize, select

IDS = ["6a66ece7/16", "2a2da059/11", "f55b09c1/190", "0470d446/620"]


def prepare(key, slot, *, window=None, stride=len(IDS)):
    trace = select(key)
    if window is not None:
        start, length = window
        trace = dict(trace, requests=trace["requests"][start:start+length])
        if len(trace["requests"]) != length:
            raise ValueError(window)
    sessions, events = normalize(trace)
    if not sessions[-1]["serial"] or sessions[-1]["peak"] > 32768:
        raise ValueError(key)
    plan = []
    first_blocks = {}
    for e, ids in zip(events, make_tokens(trace), strict=True):
        # Block IDs are local. Assign a disjoint first-token namespace to
        # prevent a one-token hit between otherwise unrelated conversations.
        first_blocks.setdefault(ids[0], len(first_blocks))
        ids[0] = 151000 + slot + stride * first_blocks[ids[0]]
        if ids[0] >= 151643:
            raise ValueError("too many distinct leading blocks for reserved namespace")
        body = dump(
            {
                "input_ids": ids,
                "sampling_params": {
                    "temperature": 0,
                    "ignore_eos": True,
                    "max_new_tokens": e["out"],
                },
                "stream": False,
            }
        ).encode()
        plan.append(
            (
                {
                    "session": e["session_id"],
                    "turn": e["turn_id"] + 1,
                    "gap": e["tool_gap_s"] or 0,
                    "prompt": len(ids),
                    "output": e["out"],
                    "digest": hashlib.sha256(body).hexdigest(),
                },
                body,
            )
        )
    return plan


def call(port, route, body=None):
    req = Request(
        f"http://127.0.0.1:{port}/" + route,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(req, timeout=150) as res:
        return res.read()


def counters(port):
    metrics = call(port, "metrics").decode()
    return [
        line
        for line in metrics.splitlines()
        if line.startswith("sglang:evicted_tokens_total{")
    ]


def count(lines):
    return int(sum(float(line.split("} ")[1].split()[0]) for line in lines))


def validate(rows):
    if not rows:
        raise ValueError("no responses")
    active = peak = 0
    times = []
    seen = set()
    ends = {}
    for row in rows:
        s = row["session"]
        if row["rid"] in seen or row["turn"] != ends.get(s, (0, 0))[0] + 1:
            raise ValueError("duplicate or unordered response")
        if (
            row["start"] + 1e-6 < ends.get(s, (0, 0))[1] + row["gap"]
            or row["end"] <= row["start"]
        ):
            raise ValueError("broken turn dependency")
        ends[s] = (row["turn"], row["end"])
        seen.add(row["rid"])
        times.extend([(row["start"], 1), (row["end"], -1)])
    for _, change in sorted(times):
        active += change
        peak = max(peak, active)
    if peak != len(ends):
        raise ValueError("insufficient concurrent requests")
    return peak


def run(port, plans, path, *, cold=True):
    if cold and not call(port, "flush_cache?timeout=10", b"{}").startswith(b"Cache flushed"):
        raise RuntimeError("cold start failed")
    before = counters(port)
    barrier = threading.Barrier(len(plans), timeout=20)
    origin = time.monotonic()

    def worker(item):
        slot, plan = item
        rows = []
        barrier.wait()
        time.sleep(slot * 0.05)
        for spec, body in plan:
            if spec["gap"]:
                time.sleep(spec["gap"])
            start = time.monotonic() - origin
            m = json.loads(call(port, "generate", body))["meta_info"]
            end = time.monotonic() - origin
            if (
                m["finish_reason"]["type"],
                m["prompt_tokens"],
                m["completion_tokens"],
            ) != ("length", spec["prompt"], spec["output"]) or not 0 <= m[
                "cached_tokens"
            ] <= spec["prompt"]:
                raise ValueError(m)
            rows.append(
                dict(
                    **spec,
                    start=start,
                    end=end,
                    rid=m["id"],
                    hits=m["cached_tokens"],
                    retractions=m.get("num_retractions", 0),
                    queue=m.get("queue_time"),
                )
            )
        return rows

    with ThreadPoolExecutor(len(plans)) as pool:
        rows = [row for group in pool.map(worker, enumerate(plans)) for row in group]
    after = counters(port)
    result = {
        "rows": rows,
        "peak": validate(rows),
        "evicted": count(after) - count(before) if after else None,
        "before": before,
        "after": after,
        "elapsed": time.monotonic() - origin,
    }
    path.write_text(json.dumps(result, indent=2))
    return result


def compare(sim, gpu):
    if not sim["rows"] or not gpu["rows"]:
        raise ValueError("empty session set")
    total = sh = gh = abs_sum = 0
    diff = []
    for a, b in zip(sim["rows"], gpu["rows"], strict=True):
        if any(a[k] != b[k] for k in ("session", "turn", "digest", "prompt", "output")):
            raise ValueError("unpaired requests")
        total += a["prompt"]
        sh += a["hits"]
        gh += b["hits"]
        abs_sum += abs(a["hits"] - b["hits"])
        if a["hits"] != b["hits"]:
            diff.append(
                {
                    "session": a["session"],
                    "turn": a["turn"],
                    "prompt": a["prompt"],
                    "sim": a["hits"],
                    "gpu": b["hits"],
                }
            )
    return {
        "requests": len(sim["rows"]),
        "total": total,
        "sim_hits": sh,
        "gpu_hits": gh,
        "sim_pct": 100 * sh / total,
        "gpu_pct": 100 * gh / total,
        "error_pp": 100 * abs(sh - gh) / total,
        "weighted_request_error_pp": 100 * abs_sum / total,
        "worst_request_pp": max(
            (100 * abs(x["sim"] - x["gpu"]) / x["prompt"] for x in diff), default=0
        ),
        "sim_evicted": sim["evicted"],
        "gpu_evicted": gpu["evicted"],
        "differences": diff,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("ports", type=int, nargs=2)
    p.add_argument(
        "--levels", type=int, nargs="+", default=[1, 2, 3, 4], choices=range(1, 5)
    )
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    if args.repeats < 1 or len(set(args.levels)) != len(args.levels):
        p.error("use positive repeats and distinct session counts")
    args.out.mkdir(parents=True, exist_ok=False)
    settings = []
    for port, device in zip(args.ports, ["cpu", "cuda"]):
        info = json.loads(call(port, "server_info"))
        check = {
            "page_size": 1,
            "radix_eviction_policy": "lru",
            "max_running_requests": 4,
            "context_length": 32768,
            "enable_metrics": True,
            "disable_overlap_schedule": True,
            "chunked_prefill_size": 2048,
        }
        if info["device"] != device or any(info[k] != v for k, v in check.items()):
            raise ValueError("backend settings mismatch")
        settings.append(
            dict(
                **check, model=info["model_path"], capacity=info["max_total_num_tokens"]
            )
        )
    if settings[0] != settings[1]:
        raise ValueError(settings)
    plans = [prepare(key, i) for i, key in enumerate(IDS)]
    (args.out / "config.json").write_text(
        json.dumps(
            dict(
                **settings[0],
                weka=REV,
                ids=IDS,
                stagger_s=0.05,
                levels=args.levels,
                repeats=args.repeats,
                mode="BLOCKING",
                namespace="isolated",
            ),
            indent=2,
        )
    )
    records = []
    for rep in range(1, args.repeats + 1):
        for n in args.levels:
            pair = []
            for port, backend in zip(args.ports, ["sim", "gpu"]):
                print(rep, n, backend, flush=True)
                pair.append(
                    run(port, plans[:n], args.out / f"{rep}-{n}-{backend}.json")
                )
            row = dict(rep=rep, level=n, **compare(*pair))
            print(row, flush=True)
            records.append(row)
            (args.out / "results.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
