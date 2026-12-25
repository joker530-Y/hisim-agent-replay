"""Select windows before replay. Never use measured cache outcomes for selection."""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from fit4060 import save
from stress import IDS, REV, prepare

EXCLUDE = {i[:8] for i in IDS} | {"240cd2e1"}


def choose():
    with open("data/events.jsonl") as source:
        return select_windows(map(json.loads, source))


def eligible_windows(events):
    history = defaultdict(list)
    choices = defaultdict(list)
    for e in events:
        key = e["session_id"]
        root = key.split("/")[0]
        if root[:8] in EXCLUDE:
            continue
        seq = history[key]
        if e["type"] == "subagent" or not (
            4096 <= e["in"] <= 32000 and 0 < e["out"] and e["out"] + e["in"] <= 32640
        ):
            seq.clear()
            continue
        if e["tool_gap_s"] is None or e["tool_gap_s"] > 3:
            seq.clear()
        seq.append(e)
        if len(seq) > 4:
            seq.pop(0)
        for n in range(2, len(seq) + 1):
            rows = seq[-n:]
            if sum(r["out"] for r in rows) <= n * 175:
                choices[root].append(
                    {
                        "key": key,
                        "start": rows[0]["event_index"],
                        "length": n,
                        "inputs": [r["in"] for r in rows],
                        "outputs": [r["out"] for r in rows],
                    }
                )
    return choices


def select_windows(events):
    choices = eligible_windows(events)
    rng = random.Random(4060)
    roots = sorted(choices)
    rng.shuffle(roots)
    selected = []
    for n, count in [(4, 8), (3, 8), (2, 16)]:
        pool = [k for k in roots if any(w["length"] == n for w in choices[k])]
        if len(pool) < count:
            raise ValueError((n, len(pool)))
        for k in pool[:count]:
            selected.append(rng.choice([w for w in choices[k] if w["length"] == n]))
            roots.remove(k)
    rng.shuffle(selected)
    return {
        "revision": REV,
        "seed": 4060,
        "eligible_roots": len(choices),
        "windows": selected,
    }


def plans(manifest):
    result = []
    for i, w in enumerate(manifest["windows"]):
        plan = prepare(
            w["key"],
            i,
            window=(w["start"], w["length"]),
            stride=len(manifest["windows"]),
        )
        if [r["prompt"] for r, b in plan] != w["inputs"] or [
            r["output"] for r, b in plan
        ] != w["outputs"]:
            raise ValueError(w)
        result.append(plan)
    return result


if __name__ == "__main__":
    m = choose()
    save(Path(sys.argv[1]), m)
    print(m["eligible_roots"], sum(sum(w["outputs"]) for w in m["windows"]))
