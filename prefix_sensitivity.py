"""Exploratory phase-branch sensitivity check. Keep frozen outputs intact."""

import sys
from pathlib import Path
from statistics import mean, median

from adaptive import peaks
from blind_report import csv_write
from budget_study import truth
from fit4060 import load, save
from prefix_report import verify_roots
from weighted_study import measures


def midpoint(draws, info, waves):
    predictions = {k: dict(v) for k, v in info["arms"]["full"].items()}
    affected = []
    for order in ("A", "B"):
        partitions = []
        for j in range(10):
            key = f"{order}-{j + 1}"
            r = info["risks"][key]
            for event in r["risks"]:
                if event["zone"] == "edge" and 0 < event["empirical"] < 1:
                    mask = [d[key][event["index"]]["hit"] == 0 for d in draws]
                    partitions.append(mask)
            rates = [100 * x / waves[key]["total"] for x in r["totals"]]
            labels = peaks(rates)
            if max(labels) != 1:
                continue
            for mask in partitions:
                if labels == list(map(int, mask)) or labels == [
                    int(not m) for m in mask
                ]:
                    centers = [
                        median(v for v, l in zip(rates, labels, strict=True) if l == b)
                        for b in (0, 1)
                    ]
                    predictions[key]["point"] = mean(centers)
                    affected.append(key)
                    break
    return predictions, affected


def setup(root):
    d = root / "sensitivity"
    d.mkdir()
    for tag in ("short", "long"):
        src = root / tag
        f = load(src / "forecasts.json")
        waves = load(src / "waves.json")
        items = []
        for j, info in enumerate(f["groups"]):
            draws = load(src / f"features-{j}.json")["draws"]
            points, keys = midpoint(draws, info, waves)
            items.append(
                {
                    "seed": info["workers"][0],
                    "frozen": info["arms"]["full"],
                    "midpoint": points,
                    "changed": keys,
                }
            )
        save(d / f"{tag}.json", items)
    plan = load(root / "short/plan.json")
    plan["validation"] = ["A10", "B10", "B11", "A11", "A12", "B12"]
    plan["purpose"] = (
        "Additional GPU-only short-output period. No competing HiSim server. Compare frozen and exploratory decision."
    )
    save(d / "plan.json", plan)


def evaluate(root):
    folder = root / "sensitivity"
    rows = []
    summary = {}
    for tag in ("short", "long"):
        src = root / tag
        waves = load(src / "waves.json")
        volatile = load(src / "forecasts.json")["volatile"]
        labels = {
            name: {
                trial: {
                    k: v[i]
                    for k, v in load(root / f"{name}.json")[tag]["observations"].items()
                    if k.startswith(o + "-")
                }
                for o in ("A", "B")
                for i in range(3)
                for trial in [o + name + str(i)]
            }
            for name in ("previous", "fresh")
        }
        if tag == "short":
            trials = load(folder / "plan.json")["validation"]
            labels["additional"] = truth(folder, waves, trials)
            save(folder / "evidence.json", verify_roots(folder / "gpu", trials, waves))
            save(folder / "additional.json", labels["additional"])
        labels["pooled"] = {
            trial: v for lib in labels.values() for trial, v in lib.items()
        }
        for period, ref in labels.items():
            for arm in ("frozen", "midpoint"):
                data = []
                for seed in load(folder / f"{tag}.json"):
                    stats, _ = measures(seed[arm], ref, {"volatile": volatile})
                    data.append(stats)
                    rows.append(
                        dict(
                            tag=tag,
                            period=period,
                            arm=arm,
                            seed=seed["seed"],
                            changed=" ".join(seed["changed"]),
                            **stats,
                        )
                    )
                entry = {
                    k: mean(r[k] for r in data)
                    for k in ("mae", "coverage", "volatile_coverage", "strict_pass")
                }
                summary[f"{tag}/{period}/{arm}"] = entry
                print(tag, period, arm, *[round(x, 4) for x in entry.values()])
    csv_write(folder / "results.csv", rows)
    save(folder / "summary.json", summary)


if __name__ == "__main__":
    (setup if sys.argv[2] == "setup" else evaluate)(Path(sys.argv[1]))
