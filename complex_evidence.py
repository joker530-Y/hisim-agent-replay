"""Extract last-match and prefix-depth evidence for the largest paired error."""

import sys
from itertools import takewhile
from pathlib import Path

from blind_report import trace_windows
from branch_capture import checked
from fit4060 import load, save


def inspect_work(work, key):
    checked(work)
    rows = [r for r in load(work / "result.json")["timeline"] if "rid" in r]
    (events,) = trace_windows(work, key, ["one"])
    names = {r["rid"]: r["id"] for r in rows}
    order = load(work / "audit.json")["arrival"]
    matches = {}
    first = {}
    for i, e in enumerate(events):
        if e["event"] == "match" and e["rid"] in names:
            matches[e["rid"]] = i
        if e["event"] == "step":
            for rid in e["rids"]:
                first.setdefault(names[rid], matches[rid])

    def evidence(k):
        idx = first[k]
        m = events[idx]
        removed = []
        steps = []
        for i, e in enumerate(events[:idx]):
            if e["event"] == "evict" and e["tag"] == m["tag"]:
                removed.append([i, e["depth"], e["depth"] - e["size"]])
            if e["event"] == "step":
                for rid, (n, base) in zip(e["rids"], e["shape"], strict=True):
                    if n > 1:
                        steps.append([i, names[rid], base, base + n])
        return {
            "arrival_rank_1based": order.index(k) + 1,
            "match_index": idx,
            "prefix_tag": m["tag"],
            "hits": m["hit"],
            "prior_evictions_same_first_token": removed,
            "last_prefills": steps[-6:],
        }

    return {r["id"]: r["hits"] for r in rows}, evidence


def evidence(root):
    w = load(root / "summary.json")["worst"]
    path = Path(str(w["rep"])) / w["policy"] / str(w["cap"])
    s, sim = inspect_work(root / "sim" / path, "sim")
    g, gpu = inspect_work(root / "gpu" / path, "gpu")
    nodes = {
        n["id"]: n["input_ids"] for n in load(root / "nodes.json") if not n.get("gate")
    }

    def common(a, b):
        return sum(
            1
            for _ in takewhile(
                lambda pair: pair[0] == pair[1], zip(nodes[a], nodes[b], strict=False)
            )
        )

    data = []
    for k in s:
        if s[k] == g[k]:
            continue
        row = {"id": k, "delta": s[k] - g[k], "sim": sim(k), "gpu": gpu(k)}
        for key in ("sim", "gpu"):
            for step in row[key]["last_prefills"]:
                step.append(common(k, step[1]))
        data.append(row)
    if sum(x["delta"] for x in data) != w["sim_hits"] - w["gpu_hits"]:
        raise ValueError("bad delta")
    save(
        root / "evidence.json",
        {
            "cell": str(path),
            "indices": "zero based after flush except arrival rank",
            "eviction_columns": ["index", "depth_before", "depth_after"],
            "prefill_columns": [
                "index",
                "id",
                "start",
                "end",
                "common_prefix_with_target",
            ],
            "differences": data,
        },
    )


if __name__ == "__main__":
    evidence(Path(sys.argv[1]))
