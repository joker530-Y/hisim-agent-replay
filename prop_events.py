"""CPU evidence aligned by logical request, independent of GPU event order."""

from collections import defaultdict

from blind_report import trace_windows
from fit4060 import load
from joint_model import trace


def decorate(folder, links, policy):
    cap = 49152
    row = trace(folder, links, cap)
    order = load(folder / "audit.json")["first_step"]
    rank = {k: i for i, k in enumerate(order)}
    for k, r in row["states"].items():
        i, j = rank[r["prev"]], rank[k]
        r["between"] = order[min(i, j) + 1 : max(i, j)]
        r.update(safe=0, protected=0)
    if policy != "tlru":
        return row
    settings = load(folder / "settings.json")
    cfg = settings["radix_eviction_policy_config"]
    if (cfg["threshold"], cfg["next_prompt_estimate"]) != (8192, 1024):
        raise ValueError("TLRU config drift")
    ids = {
        r["rid"]: r["id"]
        for r in load(folder / "result.json")["timeline"]
        if "rid" in r
    }
    (events,) = trace_windows(folder, "sim", ["one"])
    cuts = defaultdict(list)
    matches = {}
    first = {}
    choice = {}
    for idx, e in enumerate(events):
        if e["event"] == "choice":
            choice[e["node"]] = e["rank"][0]
        if e["event"] == "evict":
            phase = choice.pop(e["node"])
            if phase not in (-1, 0):
                raise ValueError("unexpected TLRU phase")
            cuts[e["tag"]].append((idx, phase, e["size"]))
        if e["event"] == "match" and e["rid"] in ids:
            matches[ids[e["rid"]]] = (idx, e["tag"])
        if e["event"] == "step":
            for rid in e["rids"]:
                k = ids[rid]
                first.setdefault(k, matches[k])
    for k, r in row["states"].items():
        before = first[r["prev"]][0]
        pos, tag = first[k]
        for idx, phase, size in cuts[tag]:
            if before < idx < pos:
                r["safe" if phase == -1 else "protected"] += size
    return row
