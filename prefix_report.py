"""Score sealed predictions. Hardware rows cannot be used by the forecaster."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from blind_trial import digest
from budget_study import truth
from fit4060 import load, save
from prefix_export import ARMS
from prefix_extract import features
from weighted_study import measures


def summarize(rows):
    fields = (
        "mae",
        "coverage",
        "width",
        "interval_score",
        "passed",
        "strict_pass",
        "volatile_coverage",
        "volatile_mae",
        "volatile_width",
        "hardware_coverage",
        "elapsed_s",
        "saved_pct",
    )
    result = {
        k: mean(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
        for k in fields
    }
    result.update(
        n=len(rows),
        worst_mae=max(r["mae"] for r in rows),
        strict_count=sum(r["strict_pass"] for r in rows),
        volatile_covered=sum(r["v_hits"] for r in rows),
        volatile_total=sum(r["volatile_n"] for r in rows),
    )
    return result


def verify_roots(folder, trials, waves):
    """Count actual root deletions preceding zero hits on reusable prefixes."""
    counts = {"eligible": 0, "zero": 0, "confirmed": 0}

    def count(trial, events):
        for j in range(10):
            limits = waves[f"{trial[0]}-{j + 1}"]["limits"]
            rows = load(folder / trial / f"{j}.json")["rows"]
            for r in features(rows, limits, events):
                if "erased" not in r:
                    continue
                counts["eligible"] += 1
                if r["hit"] == 0:
                    counts["zero"] += 1
                    counts["confirmed"] += int(r["erased"])

    index = -1
    events = []
    with (folder / "trace.events").open() as stream:
        for event in map(json.loads, stream):
            if event["event"] == "flush":
                if index >= 0:
                    count(trials[index], events)
                events = []
                index += 1
            elif index >= 0:
                events.append(event)
    if index != len(trials) - 1:
        raise ValueError("flush count mismatch")
    count(trials[index], events)
    return counts


def score_one(root, tag, cohort):
    d = root / tag
    plan = load(d / "plan.json")
    src = Path(plan["source"])
    waves = load(d / "waves.json")
    forecast = load(d / "forecasts.json")
    folder = (
        d if cohort == "fresh" else Path(load(root / "design.json")["dev_gpu"][tag])
    )
    hardware = load(folder / "plan.json")
    if Path(hardware["source"]) != src or load(folder / "gpu/settings.json") != load(
        src / "81920/settings.json"
    ):
        raise ValueError("target mismatch")
    labels = truth(folder, waves, hardware["validation"])
    evidence = verify_roots(folder / "gpu", hardware["validation"], waves)
    if len(labels) != 6 or sum(map(len, labels.values())) != 60:
        raise ValueError("need six complete orders")
    values = defaultdict(list)
    real = {}
    for trial, seq in labels.items():
        for key, y in seq.items():
            values[key].append(y)
            j = int(key.split("-")[1]) - 1
            data = load(folder / "gpu" / trial / f"{j}.json")
            real[trial, key] = [r["hits"] for r in data["rows"]]
    if not all(len(v) == 3 for v in values.values()):
        raise ValueError("incomplete hardware repeats")
    subsets = {
        "volatile": forecast["volatile"],
        "hardware": sorted(k for k, v in values.items() if len(set(v)) > 1),
    }
    records = []
    detail = []
    risk = []
    for item in forecast["groups"]:
        first = item["workers"][0]
        for arm, points in item["arms"].items():
            stats, rows = measures(points, labels, subsets)
            record = {
                "tag": tag,
                "seed": first,
                "arm": arm,
                "elapsed_s": item["elapsed_s"],
                "saved_pct": 100 * (1 - item["elapsed_s"] / forecast["fixed12_s"]),
                **stats,
                "v_hits": sum(
                    r["inside"] for r in rows if r["key"] in subsets["volatile"]
                ),
            }
            records.append(record)
            detail.extend(dict(tag=tag, seed=first, arm=arm, **r) for r in rows)
        for (trial, key), hits in real.items():
            for event in item["risks"][key]["risks"]:
                i = event["index"]
                if not 0 <= hits[i] <= event["available"]:
                    raise ValueError("invalid hardware hit")
                y = int(hits[i] == 0)
                risk.append(
                    dict(
                        tag=tag,
                        seed=first,
                        trial=trial,
                        key=key,
                        **event,
                        actual=y,
                        raw_brier=(event["empirical"] - y) ** 2,
                        brier=(event["p"] - y) ** 2,
                    )
                )
    metrics = {}
    for zone in ("all", "edge", "sweep", "quiet"):
        subset = [r for r in risk if zone == "all" or r["zone"] == zone]
        if subset:
            metrics[zone] = dict(
                n=len(subset),
                **{
                    k: mean(x[k] for x in subset)
                    for k in ("raw_brier", "brier", "actual", "p")
                },
            )
    return (
        records,
        detail,
        risk,
        {
            "fixed12_s": forecast["fixed12_s"],
            "brier": metrics,
            "evidence": evidence,
            "subsets": subsets,
            "observations": values,
            "floor": mean(abs(x - median(v)) for v in values.values() for x in v),
        },
    )


def report(root, cohort):
    if cohort not in ("fresh", "previous"):
        raise ValueError(cohort)
    sealed = load(root / "sealed.json")
    if any(f"{tag}/forecasts.json" not in sealed for tag in ("short", "long")) or any(
        digest(root / name) != h for name, h in sealed.items()
    ):
        raise ValueError("invalid prediction seal")
    results = {}
    records = []
    details = []
    risk = []
    for tag in ("short", "long"):
        data, rows, risks, stats = score_one(root, tag, cohort)
        results[tag] = stats
        records.extend(data)
        details.extend(rows)
        risk.extend(risks)
    for tag in ("short", "long", "macro"):
        subset = [r for r in records if tag == "macro" or tag == r["tag"]]
        arms = {arm: summarize([x for x in subset if x["arm"] == arm]) for arm in ARMS}
        results.setdefault(tag, {})["arms"] = arms
        for arm, m in arms.items():
            print(
                tag,
                arm,
                *[
                    round(m[k], 5)
                    for k in (
                        "mae",
                        "coverage",
                        "volatile_coverage",
                        "strict_pass",
                        "width",
                        "interval_score",
                        "saved_pct",
                    )
                ],
            )
    csv_write(root / f"{cohort}-seeds.csv", records)
    csv_write(root / f"{cohort}-waves.csv", details)
    csv_write(root / f"{cohort}-risk.csv", risk)
    save(root / f"{cohort}.json", results)


if __name__ == "__main__":
    report(Path(sys.argv[1]), sys.argv[2])
