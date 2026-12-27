"""Recompute the complete 70-quartet robustness grid from public CSV files only."""

import csv
from collections import defaultdict
from itertools import combinations, product
from math import isclose
from pathlib import Path
from statistics import mean, median

TOKENS = {"multifork": 3318813, "longfork": 4004829}
POLICIES = ("lru", "slru", "priority", "tlru")
GRID = set(product(TOKENS, POLICIES))
CODES = ["".join(x) for x in combinations("12345678", 4)]
MODES = ("full", "local", "generic", "no_tail", "center", "plain", "fixed", "previous")
SEEDS = (104729, 130363, 155921, 181081, 206369, 231701, 257053, 282089)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(x, y):
    check(isclose(x, y, abs_tol=1e-10, rel_tol=1e-10), (x, y))


def read(folder, part):
    with (folder / f"prop-{part}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            yield {
                k: v if k in ("tag", "policy", "seeds", "method") else float(v)
                for k, v in row.items()
            }


def index(folder, name, fields, keys):
    out = {}
    for r in read(folder, name):
        k = tuple(r[field] for field in fields)
        check(k not in out and r.get("cap", 49152) == 49152, (name, k))
        out[k] = r
    check(set(out) == set(keys), name + " grid")
    return out


def verify(folder):
    obs = index(
        folder,
        "observations",
        ["tag", "policy", "rep"],
        product(TOKENS, POLICIES, range(1, 11)),
    )
    costs = index(
        folder,
        "costs",
        ["tag", "policy", "rep"],
        product(TOKENS, POLICIES, range(1, 9)),
    )
    groups = index(folder, "groups", ["method", "seeds"], product(MODES, CODES))
    est = index(
        folder,
        "estimates",
        ["tag", "policy", "method", "seeds"],
        product(TOKENS, POLICIES, MODES, CODES),
    )
    events = index(
        folder, "events", ["tag", "policy", "seeds"], product(TOKENS, POLICIES, CODES)
    )
    for (_, _, i), r in costs.items():
        check(
            r["seed"] == SEEDS[int(i) - 1] and 0 < r["seconds"] <= r["wall"],
            "seed or cost",
        )
    for r in events.values():
        check(0 <= r["changes"] <= r["count"] and r["count"] > 0, "events")
        for field in ["full", "local", "generic"]:
            check(0 <= r[field] <= 1, field)
    print(
        "method MAE floor excess worst_policy coverage width interval_score passes/70"
    )
    for mode in MODES:
        by = defaultdict(list)
        measures = defaultdict(list)
        for code in CODES:
            vals = defaultdict(list)
            policies = defaultdict(list)
            for t, p in sorted(GRID):
                n = TOKENS[t]
                triple = est[t, p, mode, code]
                lo, point, hi = [triple[k] for k in ("lo", "point", "hi")]
                check(
                    0 <= lo <= point <= hi <= n
                    and all(v.is_integer() for v in [lo, point, hi]),
                    "bad bounds",
                )
                if mode == "fixed":
                    same(point, est[t, p, "full", code]["point"])
                if mode == "no_tail" and p != "tlru":
                    for field in ("point", "lo", "hi"):
                        same(triple[field], est[t, p, "full", code][field])
                hits = [obs[t, p, i]["actual"] for i in range(1, 11)]
                center = median(hits)
                for rep, y in enumerate(hits, 1):
                    check(
                        0 <= y <= n == obs[t, p, rep]["n"] and y.is_integer(),
                        "bad observation",
                    )
                    miss = max(0, lo - y, y - hi)
                    error = 100 * abs(y - point) / n
                    floor = 100 * abs(y - center) / n
                    vals["mae"].append(error)
                    vals["floor"].append(floor)
                    vals["width"].append(100 * (hi - lo) / n)
                    vals["interval_score"].append(100 * (hi - lo + 40 * miss) / n)
                    vals["coverage"].append(int(not miss))
                    policies[p].append(error - floor)
                    by[p].append(error - floor)
            results = {k: mean(v) for k, v in vals.items()}
            worst = max(map(mean, policies.values()))
            excess = results["mae"] - results["floor"]
            results.update(
                count=80,
                covered=sum(vals["coverage"]),
                samples=len(code),
                excess=excess,
                worst_policy=worst,
                worst=max(vals["mae"]),
                passed=int(
                    excess <= 0.15
                    and worst <= 0.3
                    and results["coverage"] >= 0.95
                    and len(code) <= 4
                ),
            )
            for k, v in results.items():
                same(v, groups[mode, code][k])
                measures[k].append(v)
        print(
            mode,
            *[round(mean(measures[k]), 6) for k in ["mae", "floor", "excess"]],
            round(max(map(mean, by.values())), 6),
            *[
                round(mean(measures[k]), 6)
                for k in ["coverage", "width", "interval_score"]
            ],
            sum(measures["passed"]),
        )
    print(
        "mean seconds per complete quartet across 8 conditions:",
        round(sum(x["seconds"] for x in costs.values()) / 2, 2),
    )


def check_history(folder):
    """Historical reruns are secondary diagnostics, kept separate from blind scores."""
    experiments = ("ordered", "tail", "joint", "streak")
    modes = ("full", "local", "no_tail", "center")
    codes = ["".join(v) for v in combinations("12345", 4)]
    grid = set(product(experiments, modes, codes))
    results = defaultdict(list)
    with (folder / "prop-history.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["experiment"], r["mode"], r["samples_used"])
            check(key in grid, "history grid")
            grid.remove(key)
            d = {
                k: float(v)
                for k, v in r.items()
                if k not in ("experiment", "mode", "samples_used")
            }
            same(d["count"], 80)
            same(d["samples"], 4)
            same(d["coverage"], d["covered"] / 80)
            same(d["excess"], d["mae"] - d["floor"])
            same(d["excess"], mean(d[p] for p in POLICIES))
            same(d["worst_policy"], max(d[p] for p in POLICIES))
            same(
                d["passed"],
                int(
                    d["excess"] <= 0.15
                    and d["worst_policy"] <= 0.3
                    and d["coverage"] >= 0.95
                ),
            )
            results[r["mode"]].append(d)
    check(not grid, "incomplete history")
    print("Historical stress only: mode, excess, TLRU, coverage, passes/20")
    for mode in modes:
        rows = results[mode]
        print(
            mode,
            *[
                round(mean(r[k] for r in rows), 6)
                for k in ("excess", "tlru", "coverage")
            ],
            int(sum(r["passed"] for r in rows)),
        )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent / "results")
    check_history(Path(__file__).resolve().parent / "results")
