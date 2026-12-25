"""Topological waves, ordered HTTP writes and audited scheduler admission."""

import json
import time
from graphlib import TopologicalSorter
from http.client import HTTPConnection

from complex_replay import check_times, encoded, validate
from weka_data import dump


def waves(nodes, limit=6):
    validate(nodes)
    if not 1 <= limit <= 6:
        raise ValueError("invalid limit")
    order = TopologicalSorter({n["id"]: [a for a, b in n["wait"]] for n in nodes})
    by = {n["id"]: n for n in nodes}
    level = {}
    stages = []
    for k in order.static_order():
        n = by[k]
        ready = max(
            (
                level[a] + int(b == "end" and not by[a].get("gate"))
                for a, b in n["wait"]
            ),
            default=0,
        )
        while (
            ready < len(stages)
            and sum(not by[j].get("gate") for j in stages[ready]) >= limit
        ):
            ready += 1
        if ready == len(stages):
            stages.append([])
        level[k] = ready
        stages[ready].append(k)
    return stages


def replay(nodes, port, limit):
    plan = waves(nodes, limit)
    by = {n["id"]: n for n in nodes}
    data = encoded(nodes)
    rows = {}
    sent = []
    zero = time.monotonic()

    def now():
        return time.monotonic() - zero

    for idx, group in enumerate(plan):
        count = sum(k in data for k in group)
        calls = []
        try:
            for k in group:
                n = by[k]
                bound = max((rows[a][b] for a, b in n["wait"]), default=0) + n["gap"]
                while bound > now():
                    time.sleep(max(0, bound - now()))
                r = rows[k] = {"id": k, "ready": bound, "wave": idx, "start": now()}
                if k not in data:
                    r["end"] = now()
                    continue
                body, sha = data[k]
                rid = f"fixed.{idx}.{count}.{len(calls)}"
                conn = HTTPConnection("127.0.0.1", port, timeout=150)
                calls.append((conn, n, r, rid, sha))
                payload = dump(dict(json.loads(body), rid=rid)).encode()
                conn.request(
                    "POST", "/generate", payload, {"Content-Type": "application/json"}
                )
                sent.append(k)
            for conn, n, r, rid, sha in calls:
                response = conn.getresponse()
                raw = response.read()
                if response.status != 200:
                    raise ValueError((rid, response.status, raw[:200]))
                meta = json.loads(raw)["meta_info"]
                size = len(n["input_ids"])
                if (
                    meta["id"],
                    meta["finish_reason"]["type"],
                    meta["prompt_tokens"],
                    meta["completion_tokens"],
                ) != (rid, "length", size, n["output"]) or not 0 <= meta[
                    "cached_tokens"
                ] < size:
                    raise ValueError((rid, meta))
                r.update(
                    end=now(),
                    rid=rid,
                    session=n["session"],
                    turn=n["turn"],
                    digest=sha,
                    prompt=size,
                    output=n["output"],
                    hits=meta["cached_tokens"],
                    retractions=meta.get("num_retractions", 0),
                    queue=meta.get("queue_time"),
                )
        finally:
            for conn, *_ in calls:
                conn.close()
    timeline = [rows[n["id"]] for n in nodes]
    return {
        "timeline": timeline,
        "sent": sent,
        "elapsed": now(),
        "peak": check_times(nodes, timeline, limit),
    }
