"""Audit every quartet and split from published CSVs with the Python standard library."""

from collections import defaultdict
from csv import DictReader
from itertools import combinations, product
from math import isclose
from pathlib import Path
from statistics import mean, median

SPLITS = {
    "history": (
        "original",
        "fork",
        "join",
        "parallel",
        "long",
        "fanout",
        "paired",
        "branches",
        "overlap",
        "longfork",
        "multifork",
    ),
    "stress": ("burst", "resume"),
    "blind": ("crossing", "nested"),
}
TAGS = {t: s for s, group in SPLITS.items() for t in group}
POLICIES = ("lru", "slru", "tlru", "priority")
CODES = ["".join(g) for g in combinations("12345678", 4)]
SEEDS = [104729, 130363, 155921, 181081, 206369, 231701, 257053, 282089]
MODES = (
    "transfer",
    "base",
    "global",
    "ungated",
    "no_bias",
    "no_scale",
    "constant",
    "mean",
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(x, y):
    check(isclose(x, y, abs_tol=1e-9, rel_tol=1e-9), (x, y))


def indexed(root, name, fields, keys):
    table = {}
    with (root / f"shift-{name}.csv").open(newline="") as f:
        for row in DictReader(f):
            d = {
                k: v
                if k in ("group", "tag", "policy", "split", "mode", "seeds")
                else float(v)
                for k, v in row.items()
            }
            key = tuple(d[k] for k in fields)
            check(key not in table, (name, key))
            if "tag" in d:
                check(d["split"] == TAGS[d["tag"]] and d["cap"] == 49152, "protocol")
            table[key] = d
    check(set(table) == set(keys), (name, "grid mismatch"))
    return table


def audit(row, data, code):
    n = len(data)
    mae = sum(x[0] for x in data) / n
    floor = sum(x[1] for x in data) / n
    coverage = sum(x[2] for x in data) / n
    excess = mae - floor
    policies = {
        p: sum(x[0] - x[1] for x in data if x[5] == p) * 4 / n for p in POLICIES
    }
    worst = max(policies.values())
    expected = {
        **policies,
        "count": n,
        "samples": len(code),
        "mae": mae,
        "floor": floor,
        "excess": excess,
        "coverage": coverage,
        "covered": sum(x[2] for x in data),
        "worst_policy": worst,
        "width": sum(x[3] for x in data) / n,
        "interval_score": sum(x[4] for x in data) / n,
        "worst": max(x[0] for x in data),
        "passed": int(
            excess <= 0.15 and coverage >= 0.95 and worst <= 0.30 and len(code) <= 4
        ),
    }
    for k, v in expected.items():
        same(row[k], v)


def verify(root):
    grid = ["tag", "policy"]
    costs = indexed(root, "costs", grid + ["rep"], product(TAGS, POLICIES, range(1, 9)))
    obs = indexed(
        root, "observations", grid + ["rep"], product(TAGS, POLICIES, range(1, 11))
    )
    est = indexed(
        root,
        "estimates",
        grid + ["mode", "seeds"],
        product(TAGS, POLICIES, MODES, CODES),
    )
    states = indexed(root, "states", grid + ["seeds"], product(TAGS, POLICIES, CODES))
    group_fields = ["group", "mode", "seeds"]
    groups = indexed(
        root, "groups", group_fields, product(("all", *SPLITS), MODES, CODES)
    )
    workloads = indexed(root, "workloads", group_fields, product(TAGS, MODES, CODES))
    for (_, _, i), r in costs.items():
        check(
            0 < r["seconds"] <= r["wall"] and r["seed"] == SEEDS[int(i) - 1],
            "timing or seed",
        )
    for d in (costs, obs):
        for r in d.values():
            check(1 <= r["peak"] <= 6 and r["evicted"] >= 0, "run stats")
    for t in TAGS:
        n = obs[t, "lru", 1]["n"]
        check(
            all(obs[t, p, i]["n"] == n for p, i in product(POLICIES, range(1, 11))),
            "denominator",
        )
    for mode in MODES:
        for code in CODES:
            pools = defaultdict(list)
            for t, p in product(TAGS, POLICIES):
                y = [obs[t, p, i]["actual"] for i in range(1, 11)]
                mid = median(y)
                n = obs[t, p, 1]["n"]
                center, lo, hi = [
                    est[t, p, mode, code][k] for k in ("point", "lo", "hi")
                ]
                check(
                    0 <= lo <= center <= hi <= n
                    and all(v.is_integer() for v in (lo, center, hi)),
                    "bounds",
                )
                if mode in ("constant", "no_scale"):
                    same(center, est[t, p, "transfer", code]["point"])
                if mode == "no_bias":
                    same(center, est[t, p, "base", code]["point"])
                if mode == "transfer":
                    s = states[t, p, code]
                    same(
                        s["shift_pp"],
                        100 * (center - est[t, p, "base", code]["point"]) / n,
                    )
                    check(
                        0 <= s["distance"] <= 1 and s["scale"] > 0 and s["weight"] > 0,
                        "distance",
                    )
                for v in y:
                    check(0 <= v <= n and v.is_integer(), "truth")
                    miss = max(0, lo - v, v - hi)
                    x = (
                        100 * abs(center - v) / n,
                        100 * abs(mid - v) / n,
                        int(miss == 0),
                        100 * (hi - lo) / n,
                        100 * (hi - lo + 40 * miss) / n,
                        p,
                    )
                    for field in ("all", TAGS[t], t):
                        pools[field].append(x)
            for field, data in pools.items():
                table = workloads if field in TAGS else groups
                audit(table[field, mode, code], data, code)
    print("group mode MAE floor excess coverage width passes/70")
    for field in ("all", *SPLITS):
        for mode in MODES:
            data = [groups[field, mode, c] for c in CODES]
            print(
                field,
                mode,
                *[
                    round(mean(x[k] for x in data), 6)
                    for k in ["mae", "floor", "excess", "coverage", "width"]
                ],
                int(sum(x["passed"] for x in data)),
            )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent / "results")
