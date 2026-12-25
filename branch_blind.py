"""Lock two unseen Weka mixes without looking at hardware or simulator labels."""

import json
import sys
from collections import defaultdict
from itertools import pairwise, product
from pathlib import Path
from random import Random

from blind_trial import CAPS, digest
from fetch_weka import REV, SHA
from fetch_weka import digest as source_digest
from fit4060 import load, save
from matrix_trial import POLICIES, prepared

TAGS = ("shorter", "longer")
SEED = 20271226


def pick(events, seen):
    first = defaultdict(list)
    two = defaultdict(list)

    def valid(x):
        return (
            x["type"] != "subagent"
            and x["in"] >= 128
            and x["out"] > 0
            and x["in"] + x["out"] < 32768
        )

    def entry(seq):
        return {
            "key": seq[0]["session_id"],
            "start": seq[0]["event_index"],
            "length": len(seq),
            "inputs": [e["in"] for e in seq],
            "outputs": [e["out"] for e in seq],
        }

    for a, b in pairwise(events):
        k = a["session_id"]
        if k[:8] in seen or not valid(a):
            continue
        if a["in"] >= 20480 and a["out"] <= 512:
            first[k[:8]].append(entry([a]))
        if (
            valid(b)
            and k == b["session_id"]
            and b["event_index"] == a["event_index"] + 1
            and b.get("tool_gap_s") is not None
            and 0 <= b["tool_gap_s"] <= 12
            and a["out"] + b["out"] <= 2000
        ):
            two[k[:8]].append(entry([a, b]))

    def one(records):
        return min(records, key=lambda x: (sum(x["outputs"]), x["key"], x["start"]))

    doubles = sorted([one(v) for v in two.values()], key=lambda w: sum(w["inputs"]))
    singles = [one(first[k]) for k in sorted(set(first) - set(two))]
    if len(doubles) != 8 or len(singles) < 16:
        raise ValueError((len(doubles), len(singles)))
    Random(SEED).shuffle(singles)
    singles = sorted(singles[:16], key=lambda w: sum(w["inputs"]))
    groups = {}
    for i, t in enumerate(TAGS):
        s = singles[i * 8 : (i + 1) * 8]
        Random(SEED + 11 + i).shuffle(s)
        d = doubles[i::2]
        windows = []
        for j, batch in enumerate(
            ([d[0], *s[:3]], [d[1], *s[3:6]], [d[2], d[3], *s[6:]])
        ):
            Random(SEED + 31 + 3 * i + j).shuffle(batch)
            windows.extend(batch)
        groups[t] = windows
    return groups


def schedule():
    order = []
    for rep in (1, 2, 3):
        jobs = list(product(POLICIES, CAPS))
        Random(SEED + rep).shuffle(jobs)
        for j, (p, c) in enumerate(jobs):
            for t in TAGS if (j + rep) % 2 else TAGS[::-1]:
                order.append((rep, t, p, c))
    return order


def setup(root):
    grid = root / "blind"
    if (grid / "protocol.json").exists():
        raise ValueError("already frozen")
    old = Path(load(root / "dev/protocol.json")["source"])
    seen = set(load(old / "protocol.json")["excluded_prefixes"])
    for t in ["mixed", "long"]:
        seen.update(
            w["key"][:8] for w in load(root / "dev" / t / "manifest.json")["windows"]
        )
    if len(seen) != 133 or source_digest(Path("data/traces.jsonl")) != SHA:
        raise ValueError("source or history changed")
    with open("data/events.jsonl") as f:
        groups = pick(map(json.loads, f), seen)
    if len({w["key"][:8] for wins in groups.values() for w in wins} - seen) != 24:
        raise ValueError("root contamination")
    for tag, windows in groups.items():
        m = {
            "revision": REV,
            "capacities": CAPS,
            "policies": POLICIES,
            "trials": ["A1"],
            "tag": tag,
            "windows": windows,
            "priority_by_slot": [i % 4 for i in range(12)],
            "orders": {
                "A": [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [8, 9, 10, 11]]
            },
        }
        m["requests"] = [[s for s, _ in plan] for plan in prepared(m)]
        (grid / tag).mkdir(parents=True, exist_ok=True)
        save(grid / tag / "manifest.json", m)
        print(
            tag,
            "input",
            sum(sum(windows[i]["inputs"]) for b in m["orders"]["A"] for i in b),
        )
    save(
        grid / "protocol.json",
        {
            "excluded": sorted(seen),
            "seed": SEED,
            "schedule": schedule(),
            "limits": {"mean": 0.05, "policy": 0.15, "single": 0.8, "pass": 0.98},
            "primary": "one sealed CPU forecast per load/policy/capacity vs each of three independent GPU rounds. Equal mean of 72 absolute errors. Pass per comparison <=0.8 pp.",
            "scope": "two disjoint mixes, each four two-turn and eight one-turn root windows; final four repeated hot. Preassigned before new labels.",
        },
    )
    files = [
        grid / "protocol.json",
        *(grid / t / "manifest.json" for t in TAGS),
        Path("branch_blind.py"),
        Path("data/events.jsonl"),
    ]
    (root / "split.sha256").write_text("".join(f"{digest(f)}  {f}\n" for f in files))


if __name__ == "__main__":
    setup(Path(sys.argv[1]).resolve())
