"""Recompute published high-pressure metrics without SGLang or raw traces."""

import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, median

TOKENS = {"branches": 2395791, "overlap": 3205962}
GRID = set(product(TOKENS, ("lru", "slru", "tlru", "priority")))
MODES = (
    "risk",
    "constant",
    "unadjusted",
    "memoryless",
    "binary",
    "empirical",
    "fixed3",
    "fixed4",
    "fixed5",
    "previous",
    "spread",
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(x, y):
    check(isclose(x, y, abs_tol=1e-10, rel_tol=1e-10), (x, y))


def read(folder, name):
    with (folder / f"streak-{name}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            data = {
                k: v if k in ("tag", "policy", "method") else float(v)
                for k, v in row.items()
                if v != ""
            }
            key = (row["tag"], row["policy"])
            check(key in GRID and data["cap"] == 49152, "grid mismatch")
            yield key, data


def verify(folder):
    pairs = defaultdict(list)
    truth = {}
    for key, row in read(folder, "pairs"):
        n = TOKENS[key[0]]
        p, lo, hi, y = (row[k] for k in ("point", "lo", "hi", "actual"))
        check(
            0 <= lo <= p <= hi <= n == row["n"]
            and 0 <= y <= n
            and all(v.is_integer() for v in (p, lo, hi, y)),
            "bounds",
        )
        same(y, truth.setdefault((key, row["rep"]), y))
        miss = max(0, lo - y, y - hi)
        same(row["covered"], int(miss == 0))
        same(row["width"], 100 * (hi - lo) / n)
        same(row["error"], 100 * abs(p - y) / n)
        same(row["score"], 100 * (hi - lo + 40 * miss) / n)
        pairs[key, row["method"]].append(row)
    expected = set(product(GRID, MODES))
    check(set(pairs) == expected, "methods")
    seen = set()
    by = defaultdict(list)
    for key, cell in read(folder, "cells"):
        mode = cell["method"]
        check((key, mode) not in seen, "duplicate summary")
        seen.add((key, mode))
        rows = pairs[key, mode]
        check(sorted(x["rep"] for x in rows) == list(range(1, 11)), "repeats")
        for k in ("point", "lo", "hi", "floor", "samples", "wall", "seconds"):
            check(len({x[k] for x in rows}) == 1, "changing prediction")
        center = median(r["actual"] for r in rows)
        floor = 100 * mean(abs(r["actual"] - center) for r in rows) / TOKENS[key[0]]
        same(floor, cell["floor"])
        same(floor, rows[0]["floor"])
        same(cell["count"], 10)
        same(cell["mae"] - floor, cell["excess"])
        same(cell["covered"], sum(r["covered"] for r in rows))
        same(cell["above"], sum(r["actual"] > r["hi"] for r in rows))
        same(cell["below"], sum(r["actual"] < r["lo"] for r in rows))
        same(cell["worst"], max(r["error"] for r in rows))
        for a, b in [
            ("coverage", "covered"),
            ("mae", "error"),
            ("width", "width"),
            ("interval_score", "score"),
        ]:
            same(cell[a], mean(r[b] for r in rows))
        samples = cell["samples"]
        check(samples in (3, 4, 5) and cell["wall"] >= cell["seconds"] > 0, "cost")
        if mode.startswith("fixed"):
            same(samples, int(mode[-1]))
        if mode in ("previous", "spread"):
            check(samples in (3, 5), "baseline")
        if mode in MODES[:6]:
            same(samples, pairs[key, "risk"][0]["samples"])
        fixed = pairs[key, "fixed" + str(int(samples))][0]
        for k in ["samples", "wall", "seconds"]:
            same(rows[0][k], cell[k])
            same(cell[k], fixed[k])
        if mode in ("risk", "spread"):
            for k in ["point", "lo", "hi"]:
                same(rows[0][k], fixed[k])
        if mode == "constant":
            same(rows[0]["point"], pairs[key, "risk"][0]["point"])
        by[mode].append(cell)
    check(seen == expected, "summary grid")
    traces = set()
    refs = {}
    for key, r in read(folder, "trace"):
        k = (key, r["rep"])
        check(k not in traces and k in truth, "trace grid")
        traces.add(k)
        check(
            1 <= r["reference"] <= pairs[key, "risk"][0]["samples"], "reference sample"
        )
        ref = (r["reference"], r["ref_hits"])
        check(refs.setdefault(key, ref) == ref, "changing reference")
        same(r["delta"] + r["ref_hits"], truth[k])
        check(
            abs(r["delta"]) <= r["absolute"] and 0 <= r["large"] <= r["changed"],
            "hit accounting",
        )
        check(
            bool(r["major_turn"])
            == bool(r["large"])
            == (abs(r["cpu_hit"] - r["gpu_hit"]) >= 4096),
            "first major mismatch",
        )
    check(traces == set(truth), "missing alignment")
    ages = set()
    count = defaultdict(int)
    for key, r in read(folder, "events"):
        check(r["age"] in (0, 1, 2, 3, 6) and (key, r["age"]) not in ages, "age group")
        ages.add((key, r["age"]))
        check(
            r["count"] > 0 and 0 <= r["both"] <= min(r["cut"], r["drop"]),
            "event counts",
        )
        count[key] += r["count"]
        if r["age"]:
            same(r["recover"] + r["drop"], 1)
        for field in (
            "prob",
            "brier",
            "frequency",
            "freq_brier",
            "recover_brier",
            "p_recover",
            "base_brier",
        ):
            if field in r:
                check(0 <= r[field] <= 1, field)
    check(
        set(count) == GRID
        and all(len({count[k] for k in GRID if k[0] == t}) == 1 for t in TOKENS),
        "request totals",
    )
    print("method MAE floor excess covered/80 width score mean_samples replay_s wall_s")
    for mode in MODES:
        cells = by[mode]
        print(
            mode,
            *[round(mean(r[k] for r in cells), 6) for k in ("mae", "floor", "excess")],
            int(sum(r["covered"] for r in cells)),
            *[
                round(mean(r[k] for r in cells), 5)
                for k in ("width", "interval_score", "samples")
            ],
            *[round(sum(r[k] for r in cells), 2) for k in ("seconds", "wall")],
        )

    sensitivity = defaultdict(list)
    seen = set()
    for key, row in read(folder, "sensitivity"):
        i = row["omit"]
        check(i in range(1, 6) and (key, i) not in seen, "omitted round")
        seen.add((key, i))
        p, lo, hi = (row[k] for k in ("point", "lo", "hi"))
        n = TOKENS[key[0]]
        check(
            0 <= lo <= p <= hi <= n and row["wall"] >= row["seconds"] > 0,
            "control bounds",
        )
        if i == 5:
            for k in ("point", "lo", "hi", "wall", "seconds"):
                same(row[k], pairs[key, "fixed4"][0][k])
        for sample in pairs[key, "fixed4"]:
            y = sample["actual"]
            sensitivity[i].append(
                (
                    100 * abs(y - p) / n - sample["floor"],
                    int(lo <= y <= hi),
                    100 * (hi - lo) / n,
                )
            )
    check(len(seen) == 5 * len(GRID), "sensitivity grid")
    print("omitted CPU round, excess, covered/80, width")
    for i, values in sorted(sensitivity.items()):
        excess, cover, width = zip(*values)
        print(int(i), round(mean(excess), 6), sum(cover), round(mean(width), 5))


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent / "results")
