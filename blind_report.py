"""Offline-only scoring for the frozen blind trial. Units are percentage points."""

import csv
import json
import sys
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import mean, median

from audit4060 import audit
from blind_trial import BASE, CAPS, EXCLUDE, check
from fit4060 import load, save
from holdout import plans
from stress import compare, count


def variability(gpu, sim):
    if len(gpu) != 3 or len(sim) != 3:
        raise ValueError("need three paired repeats")

    def distance(values):
        return mean(abs(a - b) for a, b in combinations(values, 2))

    return {
        "floor": mean(abs(x - median(gpu)) for x in gpu),
        "gpu_pair": distance(gpu),
        "sim_pair": distance(sim),
        "spread": max(gpu) - min(gpu),
        "fixed_first": mean(abs(x - sim[0]) for x in gpu),
        "paired": mean(abs(a - b) for a, b in zip(gpu, sim, strict=True)),
    }


def aggregate(rows):
    errors = sorted(r["error_pp"] for r in rows)
    return {
        "batches": len(errors),
        "requests": sum(r["requests"] for r in rows),
        "prompt_tokens": sum(r["total"] for r in rows),
        "mean_pp": mean(errors),
        "worst_pp": max(errors),
        "p95_pp": errors[ceil(0.95 * len(errors)) - 1],
        "ge1": sum(x >= 1 for x in errors),
        "ge05": sum(x >= 0.5 for x in errors),
        "request_pp": mean(r["weighted_request_error_pp"] for r in rows),
        "mismatches": sum(len(r["differences"]) for r in rows),
        "evict_batches": sum(r["gpu_evicted"] > 0 for r in rows),
    }


def trace_windows(folder, backend, trials):
    # Group events by the measured flush, not by wall-clock estimates.
    current = None
    n = 0
    with (folder / f"{backend}.events").open() as stream:
        for e in map(json.loads, stream):
            if e["event"] == "flush":
                if e["after"] != 0:
                    raise ValueError("uncleared phase")
                if current is not None:
                    yield current
                n += 1
                current = []
            elif current is not None:
                current.append(e)
    if current is not None:
        yield current
    if n != len(trials):
        raise ValueError("incorrect number of resets")


def evaluate(out, cap, m, prepared):
    folder = out / str(cap)
    if load(folder / "settings.json")["max_total_num_tokens"] != cap:
        raise ValueError("wrong capacity")
    if "RTX4060 step model active True" not in (folder / "sim.log").read_text():
        raise ValueError("feedback model not active")
    trials = m["trials"]
    records = []
    evidence = []
    for trial, g, s in zip(
        trials,
        trace_windows(folder, "gpu", trials),
        trace_windows(folder, "sim", trials),
        strict=True,
    ):
        offset = {"gpu": 0, "sim": 0}
        previous = {}
        order = trial[0]
        for j, group in enumerate(m["orders"][order]):
            expected = [spec for slot in group for spec, _ in prepared[slot]]
            pair = []
            for key, ev in [("sim", s), ("gpu", g)]:
                result = load(folder / trial / f"{j}-{key}.json")
                if result["peak"] != 4:
                    raise ValueError("peak")
                for spec, row in zip(expected, result["rows"], strict=True):
                    if any(row[k] != v for k, v in spec.items()):
                        raise ValueError("different inputs")
                if j and count(result["before"]) != previous[key]:
                    raise ValueError("counter discontinuity")
                previous[key] = count(result["after"])
                if (
                    result["evicted"] is None
                    and not result["before"]
                    and not result["after"]
                ):
                    result["evicted"] = 0
                ids = {row["rid"] for row in result["rows"]}
                start = offset[key]
                stop = next(
                    (
                        i
                        for i in range(start, len(ev))
                        if ev[i]["event"] == "arrival" and ev[i]["rid"] not in ids
                    ),
                    len(ev),
                )
                offset[key] = stop
                window = ev[start:stop]
                received = [e["rid"] for e in window if e["event"] == "arrival"]
                if set(received) != ids or len(ids) != len(received):
                    raise ValueError("unpaired arrivals")
                for r in audit(result, window):
                    evidence.append(
                        dict(cap=cap, trial=trial, wave=j + 1, device=key, **r)
                    )
                pair.append(result)
            records.append(
                dict(
                    cap=cap,
                    trial=trial,
                    order=order,
                    rep=int(trial[1]),
                    wave=j + 1,
                    kind="cold" if j == 0 else "hot" if j == 9 else "stream",
                    **compare(*pair),
                )
            )
        if len(g) != offset["gpu"] or len(s) != offset["sim"]:
            raise ValueError("extra requests")
    return records, evidence


def csv_write(path, items):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def summarize(records, m):
    variation = []
    for cap in CAPS:
        for order in m["orders"]:
            for wave in range(1, 11):
                rows = sorted(
                    [
                        r
                        for r in records
                        if (r["cap"], r["order"], r["wave"]) == (cap, order, wave)
                    ],
                    key=lambda r: r["rep"],
                )
                if [r["rep"] for r in rows] != [1, 2, 3]:
                    raise ValueError("incomplete replicas")
                gpu = [r["gpu_pct"] for r in rows]
                sim = [r["sim_pct"] for r in rows]
                variation.append(
                    dict(
                        cap=cap,
                        order=order,
                        wave=wave,
                        gpu1=gpu[0],
                        gpu2=gpu[1],
                        gpu3=gpu[2],
                        sim1=sim[0],
                        sim2=sim[1],
                        sim3=sim[2],
                        **variability(gpu, sim),
                    )
                )

    def group(rows):
        return {
            str(cap): aggregate([r for r in rows if cap == "all" or r["cap"] == cap])
            for cap in [*CAPS, "all"]
        }

    def passed(score):
        return score["all"]["mean_pp"] < m["threshold_pp"]["total"] and all(
            score[str(k)]["mean_pp"] < m["threshold_pp"]["each"] for k in CAPS
        )

    totals = group(records)
    trials = {t: group([r for r in records if r["trial"] == t]) for t in m["trials"]}
    v = {}
    for c in [*CAPS, "all"]:
        q = [r for r in variation if c == "all" or r["cap"] == c]
        v[str(c)] = {
            k: mean(r[k] for r in q)
            for k in [
                "floor",
                "gpu_pair",
                "sim_pair",
                "spread",
                "fixed_first",
                "paired",
            ]
        }
        v[str(c)].update(
            variable=sum(r["spread"] > 0 for r in q),
            max_spread=max(r["spread"] for r in q),
        )
    return {
        "totals": totals,
        "trial": trials,
        "passed": passed(totals),
        "stable": all(passed(x) for x in trials.values()),
        "passed_trials": [t for t, x in trials.items() if passed(x)],
        "order": {
            o: group([r for r in records if r["order"] == o]) for o in m["orders"]
        },
        "kind": {
            k: group([r for r in records if r["kind"] == k])
            for k in ("cold", "stream", "hot")
        },
        "variability": v,
    }, variation


def report(out):
    check(out)
    m = load(out / "manifest.json")
    old = {w["key"].split("/")[0] for w in load(BASE / "manifest.json")["windows"]}
    roots = {w["key"].split("/")[0] for w in m["windows"]}
    if len(roots) != 36 or roots & old or any(k[:8] in EXCLUDE for k in roots):
        raise ValueError("split overlap")
    for order in m["orders"].values():
        if (
            sorted(i for g in order[:9] for i in g) != list(range(36))
            or order[8] != order[9]
        ):
            raise ValueError("invalid permutation")
    prepared = plans(m)
    records = []
    evidence = []
    for cap in CAPS:
        r, e = evaluate(out, cap, m, prepared)
        records.extend(r)
        evidence.extend(e)
    summary, variation = summarize(records, m)
    csv_write(out / "variability.csv", variation)
    csv_write(out / "timeline.csv", evidence)
    csv_write(
        out / "waves.csv",
        [{k: v for k, v in r.items() if k != "differences"} for r in records],
    )
    save(out / "results.json", records)
    save(out / "summary.json", summary)
    print(summary["passed"], summary["stable"], summary["passed_trials"], flush=True)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
