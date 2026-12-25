"""Empirical L1 floors for forecasts held constant across hardware periods."""

import sys
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from fit4060 import load, save


def deviation(values):
    center = median(values)
    return mean(abs(v - center) for v in values)


def analyze(root):
    output = {}
    extra = load(root / "sensitivity/additional.json")
    rows = []
    for tag in ("short", "long"):
        labels = {
            k: load(root / f"{k}.json")[tag]["observations"]
            for k in ("previous", "fresh")
        }
        if tag == "short":
            labels["additional"] = {
                k: [r[k] for r in extra.values() if k in r] for k in labels["fresh"]
            }
        if any(len(v) != 3 for group in labels.values() for v in group.values()):
            raise ValueError("incomplete GPU sample")
        labels["pooled"] = {
            k: [x for group in labels.values() for x in group[k]]
            for k in labels["fresh"]
        }
        output[tag] = {}
        for period, obs in labels.items():
            output[tag][period] = mean(deviation(v) for v in obs.values())
            for key, v in obs.items():
                rows.append(
                    {
                        "workload": tag,
                        "period": period,
                        "key": key,
                        "n": len(v),
                        "min": min(v),
                        "max": max(v),
                        "optimal": median(v),
                        "floor": deviation(v),
                    }
                )
    save(root / "floors.json", output)
    csv_write(root / "periods.csv", rows)
    print(output)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
