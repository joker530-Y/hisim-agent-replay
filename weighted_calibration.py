"""Transfer one tail correction from old Weka roots. Never read a new GPU run."""

import csv
from itertools import combinations, permutations
from math import ceil
from statistics import mean

from fit4060 import load
from weighted_modes import schedule


def fit(budget):
    data = [load(d / "trajectories.json") for d in (budget / "archive", budget)]
    with (budget / "waves.csv").open() as stream:
        labels = [
            (r["key"], float(r["actual"]))
            for r in csv.DictReader(stream)
            if r["budget"] == "12"
        ]
    if len(labels) != 60:
        raise ValueError("wrong development set")
    keys = sorted(
        {
            k
            for k, _ in labels
            if len({x["rates"][k] for d in data for x in d.values()}) > 1
        }
    )
    errors = []
    counts = []
    for rows in data:
        ids = sorted(rows, key=int)
        for base in combinations(ids, 3):
            pilot = {
                o: [
                    {k: v for k, v in rows[i]["rates"].items() if k.startswith(o + "-")}
                    for i in base
                ]
                for o in ("A", "B")
            }
            jobs = schedule(pilot)
            counts.append(3 + len(jobs) / 2)
            for k in keys:
                n = sum(t[0] == k[0] for t in jobs)
                ys = [y for key, y in labels if key == k]
                for extra in permutations([i for i in ids if i not in base], 2):
                    rates = [rows[i]["rates"][k] for i in base + extra[:n]]
                    lo, hi = min(rates), max(rates)
                    errors.extend(max(0, lo - y, y - hi) for y in ys)
    errors.sort()
    return {
        "keys": keys,
        "pilot_count": len(counts),
        "mean_draws": mean(counts),
        "n": len(errors),
        "margin": errors[ceil((len(errors) + 1) * 0.9) - 1],
    }
