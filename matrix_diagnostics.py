"""Post-score structural and time alignment. No inputs to prediction."""

import csv
import sys
from pathlib import Path
from statistics import median

from align_eviction import first, streams
from blind_report import csv_write, trace_windows
from fit4060 import load, phase, save
from matrix_score import verify


def latency(events):
    samples = {"prefill": [], "decode": []}
    prev = None
    for e in events:
        if e["event"] != "step":
            continue
        if prev and set(prev["rids"]).intersection(e["rids"]):
            samples[phase(prev["shape"])].append((e["start"] - prev["start"]) * 1000)
        prev = e
    return {k + "_median_ms": median(v) for k, v in samples.items() if v}


def selected(events, rid):
    arrival = next(e for e in events if e["event"] == "arrival" and e["rid"] == rid)
    step = next(e for e in events if rid in e.get("rids", []))
    matches = [
        e
        for e in events
        if e["event"] == "match" and e["rid"] == rid and e["t"] <= step["t"]
    ]
    match = matches[-1]
    victims = [
        (events[i - 1], e)
        for i, e in enumerate(events)
        if e["event"] == "evict" and e["tag"] == match["tag"] and e["t"] <= match["t"]
    ]
    last = None
    if victims:
        choice, v = victims[-1]
        if choice["event"] != "choice" or v["node"] != choice["node"]:
            raise ValueError("unpaired leaf")
        last = {
            "remaining": v["depth"] - v["size"],
            "ms_from_arrival": round(1000 * (v["t"] - arrival["t"]), 3),
            "priority": choice["priority"],
            "rank": choice["rank"],
            "older_options": int(choice["older"]),
        }
    return {
        "phase": arrival["refresh"] % 32,
        "refresh_delta": step["refresh"] - arrival["refresh"],
        "ms_to_match": round(1000 * (match["t"] - arrival["t"]), 3),
        "hit": match["hit"],
        "last_cut": last,
    }


def diagnose(root):
    verify(root / "results.sha256")
    m = load(root / "manifest.json")
    with (root / "differences.csv").open() as f:
        bad = list(csv.DictReader(f))
    evidence = []
    clocks = []
    for p, c in m["schedule"]:
        folder = root / p / str(c)
        verify(folder / "complete.sha256")
        for trial, g, s in zip(
            m["trials"],
            trace_windows(folder, "gpu", m["trials"]),
            trace_windows(folder, "sim", m["trials"]),
            strict=True,
        ):
            key = {"policy": p, "cap": c, "trial": trial}
            ev = {"gpu": g, "sim": s}
            for k, e in ev.items():
                clocks.append({**key, "engine": k, **latency(e)})
            for j in range(len(m["orders"][trial[0]])):
                rows = [
                    r
                    for r in bad
                    if r["policy"] == p
                    and int(r["cap"]) == c
                    and r["trial"] == trial
                    and int(r["wave"]) == j + 1
                ]
                if not rows:
                    continue
                data = {k: load(folder / trial / f"{j}-{k}.json")["rows"] for k in ev}
                a, b = [streams(ev[k], data[k]) for k in ("gpu", "sim")]
                divergence = {
                    name: first(a[name], b[name], position=name == "arrival")
                    for name in ("arrival", "step", "touch", "evict", "match", "lock")
                }
                cases = []
                for r in rows:
                    case = {
                        "session": r["session"],
                        "turn": int(r["turn"]),
                        "delta": int(r["delta"]),
                    }
                    for k, e in ev.items():
                        req = next(
                            x
                            for x in data[k]
                            if x["session"] == case["session"]
                            and x["turn"] == case["turn"]
                        )
                        case[k] = selected(e, req["rid"])
                        if case[k]["hit"] != req["hits"]:
                            raise ValueError("inconsistent hit")
                    cases.append(case)
                evidence.append(
                    {
                        **key,
                        "wave": j + 1,
                        "first_divergences": divergence,
                        "cases": cases,
                    }
                )
    if sum(len(e["cases"]) for e in evidence) != len(bad):
        raise ValueError("unmatched discrepancies")
    save(root / "causes.json", evidence)
    csv_write(root / "clocks.csv", clocks)


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]))
