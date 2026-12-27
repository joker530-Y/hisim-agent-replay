"""Align experiments by logical request and scheduler step, never by wall clock."""

import sys
from pathlib import Path

from blind_report import csv_write, trace_windows
from fit4060 import load
from joint_model import LOSS, graph
from ordered_trial import workdir
from tail_model import observe


def first(a, b):
    """One-based first different position. Zero means identical sequences."""
    return next(
        (i for i, (x, y) in enumerate(zip(a, b), 1) if x != y),
        min(len(a), len(b)) + 1 if len(a) != len(b) else 0,
    )


def align(folder, key, nodes):
    data = [r for r in load(folder / "result.json")["timeline"] if "rid" in r]
    ids = {r["rid"]: r["id"] for r in data}
    audit = load(folder / "audit.json")
    (events,) = trace_windows(folder, key, ["one"])
    batches = []
    cuts = []
    first_step = {}
    for e in events:
        if e["event"] == "step":
            batch = [
                (ids[rid], shape)
                for rid, shape in zip(e["rids"], e["shape"], strict=True)
            ]
            batches.append(batch)
            for k, _ in batch:
                first_step.setdefault(k, len(batches))
        if e["event"] == "evict":
            cuts.append((e["tag"], e["depth"], e["size"]))
    if list(first_step) != audit["first_step"]:
        raise ValueError("order drift")
    return {
        "dispatch": [r["id"] for r in sorted(data, key=lambda r: r["start"])],
        "arrival": audit["arrival"],
        "order": audit["first_step"],
        "batch": batches,
        "cut": cuts,
        "step": first_step,
        "observed": observe(folder, key, nodes),
    }


def divergence(cpu, gpu, links):
    out = {
        "first_" + name: first(cpu[name], gpu[name])
        for name in ("dispatch", "arrival", "order", "batch", "cut")
    }
    a, b = cpu["observed"], gpu["observed"]
    if set(a) != set(b) or set(a) != set(links):
        raise ValueError("unpaired IDs")
    delta = {k: b[k]["hits"] - a[k]["hits"] for k in b}
    out["changed"] = sum(v != 0 for v in delta.values())
    out["large"] = sum(abs(v) >= LOSS for v in delta.values())
    out["delta"] = sum(delta.values())
    out["absolute"] = sum(abs(v) for v in delta.values())
    k = next((k for k in gpu["order"] if delta[k]), None)
    out["first_hit"] = gpu["order"].index(k) + 1 if k else 0
    k = next((k for k in gpu["order"] if abs(delta[k]) >= LOSS), None)
    out["major_turn"] = list(links).index(k) + 1 if k else 0
    prev = links[k][0] if k else None
    gaps = []
    for key, t in [("cpu", cpu), ("gpu", gpu)]:
        order = t["order"]
        out[key + "_rank"] = order.index(k) + 1 if k else 0
        out[key + "_batch"] = t["step"][k] if k else 0
        out[key + "_hit"] = t["observed"][k]["hits"] if k else 0
        out[key + "_cut"] = t["observed"][k]["loss"] if k else 0
        if prev:
            i, j = order.index(prev), order.index(k)
            gaps.append((i < j, tuple(order[min(i, j) + 1 : max(i, j)])))
    out["different_gap"] = int(gaps[0] != gaps[1]) if gaps else -1
    out["earlier_order"] = (
        int(0 < out["first_order"] <= max(out["cpu_rank"], out["gpu_rank"]))
        if k
        else -1
    )
    return out


def historical(src, out):
    """Inspect first-round CPU vs each old GPU replay before new evaluation."""
    rows = []
    for t, p, c in load(src / "protocol.json")["cases"]:
        if c != 49152:
            continue
        nodes = load(src / (t + ".json"))
        links = graph(nodes)
        a = align(workdir(src, "sim", "natural", 1, t, p, c), "sim", nodes)
        for rep in range(1, 11):
            b = align(workdir(src, "gpu", "natural", rep, t, p, c), "gpu", nodes)
            rows.append(dict(tag=t, policy=p, rep=rep, **divergence(a, b, links)))
    csv_write(out / "history-trace.csv", rows)


if __name__ == "__main__":
    historical(Path(sys.argv[1]), Path(sys.argv[2]))
