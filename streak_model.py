"""Duration-dependent loss and recovery model for 49,152-token natural replay."""

from collections import defaultdict
from math import ceil, sqrt
from statistics import mean, median, pstdev

from joint_model import LOSS

MAX_AGE = 6


def ages(row):
    out = {}
    for k, r in row["states"].items():
        prev = out.get(r["prev"], 0)
        out[k] = prev + 1 if r["drop"] else 0
    return out


def bucket(a):
    return min(a, 3) if a < 6 else 6


def keys(policy, r, age):
    depth = int(r["depth"] >= 16384)
    phase = r["phase"]
    if age is None:
        return [
            phase,
            f"{phase}/all",
            f"{phase}/all/{depth}",
            f"{phase}/all/{depth}/{policy}",
        ]
    return [
        phase,
        f"{phase}/{bucket(age)}",
        f"{phase}/{bucket(age)}/{depth}",
        f"{phase}/{bucket(age)}/{depth}/{policy}",
    ]


def prior(cases):
    """Historical counts and fractional loss severity conditional on dropping."""
    cases = list(cases)
    tab = defaultdict(lambda: [0, 0, 0.0])
    for case in cases:
        for row in case["gpu"]:
            age = ages(row)
            for r in row["states"].values():
                for key in (
                    keys(case["policy"], r, age.get(r["prev"], 0))
                    + keys(case["policy"], r, None)[1:]
                ):
                    t = tab[key]
                    t[0] += 1
                    t[1] += r["drop"]
                    t[2] += r["loss"] / r["depth"] * r["drop"]
    # Shrunk per-policy displacement per token lost in an ongoing run.
    slopes = defaultdict(lambda: [0.0, 0.035])
    for case in cases:
        p = case["policy"]
        rows = case["sim"][: choose(case["sim"], p)]
        tail = risk(rows, p)["tail"]
        target = median(r["total"] for r in case["gpu"])
        base = mean(r["total"] for r in rows)
        slopes[p][0] += tail * (target - base) / rows[0]["n"]
        slopes[p][1] += tail * tail
    tab["slopes"] = {p: max(-0.06, min(0.06, a / b)) for p, (a, b) in slopes.items()}
    return dict(tab)


def hazard(table, p, r, age):
    prob, size = 0.25, 0.8
    for key, weight in zip(keys(p, r, age), (2, 20, 16, 12)):
        n, d, lost = table.get(key, (0, 0, 0))
        prob = (d + weight * prob) / (n + weight)
        size = (lost + weight * size) / (d + weight)
    return prob, size


def risk(rows, policy):
    n = rows[0]["n"]
    totals = [r["total"] for r in rows]
    runs = [ages(r) for r in rows]
    exposure = mean(sum(v["loss"] for v in r["states"].values()) for r in rows) / n
    tail = (
        mean(
            sum(r["states"][k]["loss"] for k, v in a.items() if v >= 3)
            for r, a in zip(rows, runs)
        )
        / n
    )
    spread = (max(totals) - min(totals)) / n
    changed = sum(
        len({r["states"][k]["drop"] for r in rows}) > 1 for k in rows[0]["states"]
    )
    order = sum(
        len({r["states"][k]["phase"] for r in rows}) > 1 for k in rows[0]["states"]
    )
    structural = exposure + 0.6 * tail
    value = structural + 4 * spread + 0.003 * changed + 0.001 * order
    return {
        "exposure": exposure,
        "tail": tail,
        "spread": spread,
        "changed": changed,
        "order": order,
        "value": value,
        "high": value
        >= {"lru": 0.45, "slru": 0.33, "tlru": 0.36, "priority": 0.34}[policy],
    }


def choose(rows, policy):
    if len(rows) < 3:
        raise ValueError("three CPU samples required")
    first = risk(rows[:3], policy)
    if first["value"] < 0.14:
        return 3
    if len(rows) == 3:
        return 4
    fourth = risk(rows[:4], policy)
    return 5 if first["high"] or fourth["high"] or fourth["spread"] > 0.014 else 4


def losses(rows, policy, table, mode):
    """Propagate probability mass for run lengths 0,1,...,5,6+ in logical order."""
    history = [ages(t) for t in rows]
    dist = {}
    out = {}
    for k, r in rows[0]["states"].items():
        j = r["prev"]
        samples = [t["states"][k] for t in rows]
        prior_age = [h.get(j, 0) for h in history]
        previous = dist.get(j, [1.0])
        mass = [0.0] * (MAX_AGE + 1)
        lost = rec = 0.0
        keep = [u["loss"] for u in samples if not u["drop"]]
        base = mean(keep) if keep else 0.0
        for age, weight in enumerate(previous):
            if not weight:
                continue
            a = age if mode != "memoryless" else None
            weights = [
                1.0 if mode == "memoryless" or bucket(a) == bucket(b) else 0.4
                for b in prior_age
            ]
            expected = [hazard(table, policy, u, a) for u in samples]
            q = mean(e[0] for e in expected)
            fraction = mean(e[1] for e in expected)
            drops = sum(w * u["drop"] for w, u in zip(weights, samples))
            observed = sum(w * u["loss"] * u["drop"] for w, u in zip(weights, samples))
            prob = (drops + 0.6 * q) / (sum(weights) + 0.6)
            size = (observed + 0.5 * fraction * r["depth"]) / (drops + 0.5)
            size = max(LOSS, min(r["depth"], size))
            if mode == "binary":
                size = r["depth"]
            mass[0] += weight * (1 - prob)
            mass[min(MAX_AGE, age + 1)] += weight * prob
            if age:
                rec += weight * (1 - prob)
            lost += weight * (prob * size + (1 - prob) * base)
        dist[k] = mass
        out[k] = {
            "drop": sum(mass[1:]),
            "recovery": rec,
            "loss": lost,
            "continued": sum(mass[2:]),
        }
    return out


def forecast(rows, policy, table, mode="full"):
    n = rows[0]["n"]
    if any(t["n"] != n or t.get("inputs") != rows[0].get("inputs") for t in rows):
        raise ValueError("unpaired rows")
    stats = risk(rows, policy)
    vals = [t["total"] for t in rows]
    baseline = 0.65 * mean(vals) + 0.35 * median(vals)
    estimates = losses(rows, policy, table, mode)
    observed = mean(sum(v["loss"] for v in r["states"].values()) for r in rows)
    adjustment = observed - sum(u["loss"] for u in estimates.values())
    limit = min(0.007 * n, 0.04 * observed)
    bias = table.get("slopes", {}).get(policy, 0) * stats["tail"] * n
    shift = max(-limit, min(limit, adjustment)) * 0.23
    if mode != "unadjusted":
        shift += max(-0.005 * n, min(0.005 * n, bias))
    point = round(baseline + (0 if mode == "empirical" else shift))
    point = min(n, max(0, point))
    # Common scheduling shocks can erase multiple contiguous turns.
    noise = n * (0.0025 + 0.031 * stats["exposure"] + 0.018 * stats["tail"])
    sd = pstdev(vals)
    radius = sqrt(noise**2 + 0.6 * sd**2)
    skew = max(-0.2, min(0.2, (mean(vals) - median(vals)) / radius * 0.4))
    return {
        "n": n,
        "point": point,
        "radius": radius,
        "skew": skew,
        "stats": stats,
        "shift": shift,
        "samples": len(rows),
        "events": estimates,
    }


def band(x, params, constant=False):
    p = x["point"]
    if constant:
        lo = hi = params["fixed"] * x["n"]
    else:
        lo = params["q"] * x["radius"] * (1 - x["skew"])
        hi = params["q"] * x["radius"] * (1 + x["skew"])
    return [p, max(0, p - ceil(lo)), min(x["n"], p + ceil(hi))]
