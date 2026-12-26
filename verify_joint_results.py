"""Recompute blind metrics using only the released aggregate CSVs, standard library."""

import csv
from collections import defaultdict
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

METHODS = (
    "adaptive",
    "joint3",
    "joint5",
    "median5",
    "no_state",
    "no_chain",
    "no_order",
    "symmetric",
    "constant",
    "previous",
)
N = {"paired": 2026284, "fanout": 1908888}


def read(folder, name):
    with (folder / f"joint-{name}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            yield {
                k: (
                    v
                    if k in ("tag", "policy", "method", "prev", "device")
                    else float(v)
                )
                for k, v in row.items()
            }


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def same(a, b):
    check(
        isfinite(a) and isfinite(b) and isclose(a, b, rel_tol=1e-10, abs_tol=1e-10),
        (a, b),
    )


def verify(folder):
    grid = set(product(N, ["lru", "slru", "tlru", "priority"], [49152, 81920]))
    pairs = defaultdict(list)
    actual = {}

    def key(r):
        return (r["tag"], r["policy"], r["cap"])

    for r in read(folder, "pairs"):
        k = key(r)
        i = k + (r["rep"],)
        y = r["actual"]
        n = N[r["tag"]]
        check(
            y == actual.setdefault(i, y) and 0 <= y <= n == r["n"],
            "inconsistent target",
        )
        p, lo, hi = r["point"], r["lo"], r["hi"]
        check(
            0 <= lo <= p <= hi <= n and all(v.is_integer() for v in (lo, hi, p, y)),
            "bounds",
        )
        miss = max(0, lo - y, y - hi)
        same(r["error"], 100 * abs(y - p) / n)
        same(r["covered"], int(not miss))
        same(r["width"], 100 * (hi - lo) / n)
        same(r["score"], 100 * (hi - lo + 40 * miss) / n)
        pairs[k, r["method"]].append(r)
    expected = set(product(grid, METHODS))
    check(set(pairs) == expected, "grid")
    seen = set()
    by = defaultdict(list)
    for cell in read(folder, "cells"):
        k = key(cell)
        name = cell["method"]
        rows = pairs[k, name]
        check(
            (k, name) not in seen
            and sorted(r["rep"] for r in rows) == list(range(1, 11)),
            "repeats",
        )
        seen.add((k, name))
        center = median(r["actual"] for r in rows)
        floor = 100 * mean(abs(r["actual"] - center) for r in rows) / N[k[0]]
        for field in ("wall", "seconds", "samples", "point", "lo", "hi", "floor"):
            check(len({r[field] for r in rows}) == 1, field)
        ref = pairs[k, "adaptive"][0]
        if name in ("constant", "symmetric"):
            same(rows[0]["point"], ref["point"])
        for field in ("wall", "seconds", "samples"):
            target = (
                "joint5"
                if name in ("previous", "median5")
                else name
                if name in ("joint3", "joint5")
                else "adaptive"
            )
            same(cell[field], pairs[k, target][0][field])
            same(cell[field], rows[0][field])
        check(
            cell["samples"] in {"joint3": [3], "joint5": [5]}.get(name, [3, 5, 7])
            and cell["wall"] >= cell["seconds"] > 0,
            "cost",
        )
        same(floor, rows[0]["floor"])
        same(floor, cell["floor"])
        same(cell["count"], 10)
        same(cell["worst"], max(r["error"] for r in rows))
        same(cell["covered"], sum(r["covered"] for r in rows))
        same(cell["below"], sum(r["actual"] < r["lo"] for r in rows))
        same(cell["above"], sum(r["actual"] > r["hi"] for r in rows))
        for out, src in [
            ("coverage", "covered"),
            ("interval_score", "score"),
            ("mae", "error"),
            ("width", "width"),
        ]:
            same(cell[out], mean(r[src] for r in rows))
        same(cell["excess"], cell["mae"] - floor)
        by[name].append(cell)
    check(seen == expected, "incomplete summary")
    runs = set()
    for run in read(folder, "runs"):
        k = key(run)
        i = run["rep"]
        device = run["device"]
        check(device in ("gpu", "sim") and k in grid, "unknown run")
        check((k, device, i) not in runs, "duplicate run")
        runs.add((k, device, i))
        if device == "gpu":
            same(run["rate"], 100 * actual[k + (i,)] / N[k[0]])
        check(
            0 <= run["repeated"] <= run["drops"]
            and 0 <= run["majority_flips"] <= run["cross_pairs"],
            "run stats",
        )
    check(
        runs
        == {
            (k, d, i)
            for k in grid
            for d in ("gpu", "sim")
            for i in range(
                1, 1 + (10 if d == "gpu" else int(pairs[k, "adaptive"][0]["samples"]))
            )
        },
        "run grid",
    )
    events = defaultdict(dict)
    for row in read(folder, "events"):
        k = key(row)
        label = row["prev"]
        check(
            label in ("all", "lost", "retained", "initial")
            and label not in events[k]
            and row["count"] > 0,
            "event group",
        )
        events[k][label] = row
    check(set(events) == grid, "events")
    for k, groups in events.items():
        whole = groups.pop("all")
        same(whole["count"], sum(r["count"] for r in groups.values()))
        same(whole["count"], 1030 if k[0] == "fanout" else 930)
        for field in set(whole) - {"tag", "policy", "cap", "prev", "count"}:
            same(
                whole[field],
                sum(r[field] * r["count"] for r in groups.values()) / whole["count"],
            )
            check(all(0 <= r[field] <= 1 for r in groups.values()), field)
    print(
        "method MAE floor excess covered/160 width score mean_samples replay_s wall_s"
    )
    for k in grid:
        name = "joint3" if pairs[k, "adaptive"][0]["samples"] == 3 else "joint5"
        by["budget"].append(next(r for r in by[name] if key(r) == k))
    for name in (*METHODS, "budget"):
        cells = by[name]
        print(
            name,
            *[round(mean(r[k] for r in cells), 6) for k in ("mae", "floor", "excess")],
            int(sum(r["covered"] for r in cells)),
            *[
                round(mean(r[k] for r in cells), 5)
                for k in ("width", "interval_score", "samples")
            ],
            *[round(sum(r[k] for r in cells), 2) for k in ("seconds", "wall")],
        )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent / "results")
