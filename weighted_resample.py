"""Matched, exhaustive trajectory subsets. No extrapolated wall times."""

import csv
import sys
from functools import cache
from itertools import combinations, permutations
from pathlib import Path

import adaptive
from fit4060 import load, save
from weighted_export import METHODS, variant, volatile
from weighted_modes import schedule
from weighted_study import load_locked, measures, summarize


def evaluate(data, orders, margin, ref, keys):
    @cache
    def column(k, ids, method):
        rows = [data[k][i] for i in ids]
        return variant(rows, orders[k], method, margin)[0]

    @cache
    def metric(a, b, method):
        points = column("A", a, method) | column("B", b, method)
        scores = measures(points, ref, {"volatile": keys})[0]
        return dict(**scores, draws=(len(a) + len(b)) / 2)

    ids = range(12)
    results = {}
    for base in combinations(ids, 3):
        pilot = {k: [rows[i] for i in base] for k, rows in data.items()}
        old, new = adaptive.schedule(pilot), schedule(pilot)
        for tail in permutations([i for i in ids if i not in base], 2):
            for policy, jobs in [
                ("fixed5", ["A", "A", "B", "B"]),
                ("range", old),
                ("uncertainty", new),
            ]:
                a, b = [
                    tuple(sorted(base + tail[: sum(t.startswith(k) for t in jobs)]))
                    for k in ("A", "B")
                ]
                for method in METHODS:
                    results.setdefault(policy + "_" + method, []).append(
                        metric(a, b, method)
                    )
    return {name: summarize(items) for name, items in results.items()}


def run(root, mode):
    margin = load(root / "transfer.json")["margin"]
    if mode == "blind":
        _plan, base, ref, groups = load_locked(root)
        orders = load(root / "manifest.json")["orders"]
        sources = {"blind": base["draws"]}
        keys = groups["volatile"]
    elif mode == "development":
        budget = Path(load(root / "plan.json")["budget"])
        src = Path(load(budget / "plan.json")["source"])
        orders = load(src / "manifest.json")["orders"]
        ref = {}
        with (budget / "waves.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["budget"] == "12":
                    ref.setdefault(row["trial"], {})[row["key"]] = float(row["actual"])
        sources = {}
        for name, folder in [("archive", budget / "archive"), ("budget", budget)]:
            traces = load(folder / "trajectories.json")
            sources[name] = {
                k: [
                    {
                        key: y
                        for key, y in traces[str(i)]["rates"].items()
                        if key.startswith(k + "-")
                    }
                    for i in range(1, 13)
                ]
                for k in orders
            }
        keys = volatile(
            {k: [r for d in sources.values() for r in d[k]] for k in orders}
        )
    else:
        raise ValueError(mode)
    for name, data in sources.items():
        result = evaluate(data, orders, margin, ref, keys)
        save(root / (name + "-resampling.json"), result)
        for label, stats in result.items():
            print(
                name,
                label,
                *[
                    round(stats[k], 4) if stats[k] is not None else None
                    for k in (
                        "draws",
                        "mae",
                        "coverage",
                        "volatile_coverage",
                        "passed",
                        "strict_pass",
                    )
                ],
                flush=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
