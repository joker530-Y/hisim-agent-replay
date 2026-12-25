"""Verify traces then evaluate untouched GPU repeats and interval sharpness."""

import json
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median

from audit4060 import audit
from blind_report import csv_write
from fit4060 import load, save
from risk_model import ARMS, pct


def verify(folder, waves):
    trials = load(folder / "done.json")
    iterator = iter(trials)
    trial = None
    events = []

    def check_trace(name, trace):
        offset = 0
        for j in range(10):
            obj = load(folder / name / f"{j}.json")
            ids = {r["rid"] for r in obj["rows"]}
            if obj["peak"] != 4:
                raise ValueError("incorrect concurrency")
            specs = waves[f"{name[0]}-{j + 1}"]["specs"]
            for spec, row in zip(specs, obj["rows"], strict=True):
                if any(spec[k] != row[k] for k in spec):
                    raise ValueError("changed request")
            stop = next(
                (
                    i
                    for i in range(offset, len(trace))
                    if trace[i]["event"] == "arrival" and trace[i]["rid"] not in ids
                ),
                len(trace),
            )
            window = trace[offset:stop]
            if len([x for x in window if x["event"] == "arrival"]) != len(ids):
                raise ValueError("unexpected arrival")
            if obj["evicted"] is None and not obj["before"] and not obj["after"]:
                obj["evicted"] = 0
            audit(obj, window)
            offset = stop
        if offset != len(trace):
            raise ValueError("unused events")

    with (folder / "trace.events").open() as f:
        for event in map(json.loads, f):
            if event["event"] == "flush":
                if event["after"] != 0:
                    raise ValueError("refresh not reset")
                if trial:
                    check_trace(trial, events)
                trial = next(iterator)
                events = []
            elif trial:
                events.append(event)
    if not trial or next(iterator, None) is not None:
        raise ValueError("incomplete trace")
    check_trace(trial, events)
    return trials


def interval_stats(actual, lower, upper, level):
    if not 0 <= lower <= upper <= 100:
        raise ValueError("invalid interval")
    outside = max(lower - actual, actual - upper, 0)
    return (int(outside == 0), upper - lower, upper - lower + 2 * outside / (1 - level))


def evaluate(out):
    plan = load(out / "plan.json")
    locked = load(out / "predictions.json")
    waves = locked["waves"]
    level = locked["level"]
    if verify(out / "base", waves) != ["A0", "B0"]:
        raise ValueError("missing baseline")
    verified = []
    for w in plan["workers"]:
        verified.extend(verify(out / str(w), waves))
    if sorted(verified) != sorted(
        f"{name}{i + 1:02}" for i in range(plan["draws"]) for name in "AB"
    ):
        raise ValueError("missing simulations")
    if verify(out / "gpu", waves) != plan["validation"]:
        raise ValueError("incomplete GPU run")
    records = []
    outcomes = defaultdict(list)
    for trial in plan["validation"]:
        for j in range(10):
            key = f"{trial[0]}-{j + 1}"
            wave = waves[key]
            rows = load(out / "gpu" / trial / f"{j}.json")["rows"]
            hits = [r["hits"] for r in rows]
            actual = pct(hits, wave["total"])
            outcomes[key].append(actual)
            for arm, model in wave["arms"].items():
                raw, rwidth, rscore = interval_stats(
                    actual, model["lo"], model["hi"], level
                )
                inside, width, score = interval_stats(
                    actual, model["lower"], model["upper"], level
                )
                brier = miss_brier = lost = at_risk = 0
                for h, r in zip(hits, model["risk"], strict=True):
                    if h > r["available"]:
                        raise ValueError("unmodeled prefix")
                    if not r["available"]:
                        continue
                    at_risk += 1
                    lost += h < r["available"]
                    brier += (int(h < r["available"]) - r["loss"]) ** 2
                    miss_brier += (int(h == 0) - r["miss"]) ** 2
                records.append(
                    {
                        "arm": arm,
                        "trial": trial,
                        "wave": j + 1,
                        "actual": actual,
                        "prediction": model["point"],
                        "error": abs(actual - model["point"]),
                        "expected_error": abs(actual - model["expected"]),
                        "raw_lower": model["lo"],
                        "raw_upper": model["hi"],
                        "raw_inside": raw,
                        "raw_width": rwidth,
                        "raw_score": rscore,
                        "lower": model["lower"],
                        "upper": model["upper"],
                        "inside": inside,
                        "width": width,
                        "score": score,
                        "brier_sum": brier,
                        "miss_sum": miss_brier,
                        "eligible": at_risk,
                        "lost": lost,
                        "requests": len(rows),
                    }
                )
    result = {}
    for arm in ARMS:
        rows = [r for r in records if r["arm"] == arm]

        def stat(field, sub=rows):
            return mean(r[field] for r in sub)

        def total(field, sub=rows):
            return sum(r[field] for r in sub)

        y = total("eligible")
        subgroups = {
            k: [r for r in rows if r["trial"] == k] for k in plan["validation"]
        }
        subgroups.update({k: [r for r in rows if r["trial"][0] == k] for k in "AB"})
        subgroups["hot"] = [r for r in rows if r["wave"] == 10]
        result[arm] = {
            "mae": stat("error"),
            "expected_mae": stat("expected_error"),
            "n": len(rows),
            "requests": total("requests"),
            "ge1": sum(r["error"] >= 1 for r in rows),
            "worst": max(r["error"] for r in rows),
            "p95": sorted(r["error"] for r in rows)[ceil(0.95 * len(rows)) - 1],
            "raw_covered": total("raw_inside"),
            "raw_width": stat("raw_width"),
            "raw_score": stat("raw_score"),
            "covered": total("inside"),
            "width": stat("width"),
            "interval_score": stat("score"),
            "brier": total("brier_sum") / y,
            "miss_brier": total("miss_sum") / y,
            "eligible": y,
            "lost": total("lost"),
            "margin": locked["margin"][arm],
            "subgroups": {
                k: {
                    "mae": stat("error", v),
                    "covered": total("inside", v),
                    "n": len(v),
                    "width": stat("width", v),
                }
                for k, v in subgroups.items()
            },
        }
    floor = mean(abs(x - median(group)) for group in outcomes.values() for x in group)
    csv_write(out / "ablation.csv", records)
    save(out / "summary.json", {"arms": result, "floor": floor, "outcomes": outcomes})
    for a, r in result.items():
        print(a, r["mae"], r["covered"], r["width"])
    print("fixed prediction floor", floor)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
