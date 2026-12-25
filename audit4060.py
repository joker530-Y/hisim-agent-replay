"""Join RPCs with scheduler and tree events, then compare with fixed GPU runs."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

from fit4060 import load, phase, samples, save
from stress import compare, validate


def audit(result, events):
    rows = result["rows"]
    ids = {r["rid"] for r in rows}
    validate(rows)
    arrivals = {e["rid"]: i for i, e in enumerate(events) if e["event"] == "arrival"}
    start = min(arrivals[r] for r in ids)
    stop = next(
        (
            i
            for i in range(start, len(events))
            if events[i]["event"] == "arrival" and events[i]["rid"] not in ids
        ),
        len(events),
    )
    window = events[start:stop]
    zero = window[0]["t"]
    removed = [e for e in window if e["event"] == "evict"]
    if (
        any(e["locks"] for e in removed)
        or sum(e["size"] for e in removed) != result["evicted"]
    ):
        raise ValueError("locked eviction or counter mismatch")
    evidence = []
    for row in rows:
        rid = row["rid"]
        first = next(i for i, e in enumerate(window) if rid in e.get("rids", []))
        matches = [
            e for e in window[:first] if e["event"] == "match" and e["rid"] == rid
        ]
        final = matches[-1]
        if row["retractions"] or final["hit"] != row["hits"]:
            raise ValueError(f"cannot attribute response to last match: {rid}")
        touches = [
            e
            for e in window[:first]
            if e["event"] == "match"
            and not e["rid"]
            and e["tag"] == final["tag"]
            and e["requested"] == row["prompt"]
            and e["t"] >= events[arrivals[rid]]["t"]
        ]
        prior = [e for e in removed if e["tag"] == final["tag"] and e["t"] < final["t"]]
        last = prior[-1] if prior else None
        evidence.append(
            {
                "session": row["session"][:8],
                "turn": row["turn"],
                "arrival": events[arrivals[rid]]["t"] - zero,
                "match": final["t"] - zero,
                "first_step": window[first]["t"] - zero,
                "first_hit": matches[0]["hit"],
                "final_hit": final["hit"],
                "hits": row["hits"],
                "touches": len(touches),
                "last_touch": touches[-1]["t"] - zero if touches else None,
                "touch_hit": touches[-1]["hit"] if touches else None,
                "last_eviction": last["t"] - zero if last else None,
                "depth_after": last["depth"] - last["size"] if last else None,
            }
        )
    return evidence


def report(folder, modes=("base", "prefill", "decode", "full")):
    config = load(folder / "base/config.json")
    keys = [
        f"{i}-{n}" for i in range(1, config["repeats"] + 1) for n in config["levels"]
    ]
    timeline = []
    scores = {}
    timings = {}
    gpu = {k: load(folder / "base" / f"{k}-gpu.json") for k in keys}
    training = {rid for b in load(folder / "training.json") for rid in b["ids"]}
    if training.intersection(r["rid"] for g in gpu.values() for r in g["rows"]):
        raise ValueError("training overlap")
    for mode in ("gpu", *modes):
        path = folder / (("sim" if mode == "base" else mode) + ".events")
        events = list(map(json.loads, path.read_text().splitlines()))
        if (folder / "source.txt").exists():
            resets = [e["after"] for e in events if e["event"] == "flush"]
            if resets != [0] * len(keys):
                raise ValueError(
                    f"{mode}: missing controlled flush or stale refresh counter"
                )
        tests = (
            gpu
            if mode == "gpu"
            else {k: load(folder / mode / f"{k}-sim.json") for k in keys}
        )
        for k, result in tests.items():
            timeline.extend(dict(mode=mode, run=k, **r) for r in audit(result, events))
        ids = {r["rid"] for g in tests.values() for r in g["rows"]}
        with path.open() as stream:
            steps = list(samples(stream, ids))
        timings[mode] = {
            key: median(dt for shape, dt in steps if phase(shape) == key) * 1000
            for key in ("prefill", "decode")
        }
        if mode == "gpu":
            continue
        paired = {k: compare(tests[k], gpu[k]) for k in keys}
        scores[mode] = dict(
            pairs=paired,
            **{
                key: mean(x[key] for x in paired.values())
                for key in ("error_pp", "weighted_request_error_pp")
            },
        )
        print(
            mode,
            [round(p["error_pp"], 3) for p in paired.values()],
            round(scores[mode]["error_pp"], 4),
            round(scores[mode]["weighted_request_error_pp"], 4),
        )
    with (folder / "timeline.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timeline[0]))
        writer.writeheader()
        writer.writerows(timeline)
    save(folder / "audit.json", {"scores": scores, "step_ms": timings})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if (root / "source.txt").exists():
        report(root, ("base", "full"))
    else:
        report(root)
