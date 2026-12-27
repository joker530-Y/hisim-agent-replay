"""Estimate how differences in scheduling order propagate into future cache losses."""

from collections import defaultdict
from itertools import combinations
from math import ceil, sqrt
from statistics import mean, median, pstdev


def disagreement(seq):
    pairs = list(combinations(seq, 2))
    return sum(a != b for a, b in pairs) / len(pairs)


def describe(rows, p):
    """Use four CPU trajectories only. State is propagated along a logical branch."""
    if len(rows) != 4 or any(
        r["n"] != rows[0]["n"] or r.get("inputs") != rows[0].get("inputs") for r in rows
    ):
        raise ValueError("expected four paired scenarios")
    n = rows[0]["n"]
    values = [r["total"] for r in rows]
    events = {}
    for k, r in rows[0]["states"].items():
        sample = [t["states"][k] for t in rows]
        depth = r["depth"]
        loss = [x["loss"] for x in sample]
        reorder = disagreement([(x["gap"] < 0, x["between"]) for x in sample])
        phase = disagreement([x["phase"] for x in sample])
        local = 0.55 * reorder + 0.45 * phase
        previous = events.get(r["prev"])
        inherited = (
            (0.67 * previous["shock"] + 0.33 * previous["spread"]) if previous else 0.0
        )
        shock = local + (1 - local) * 0.7 * inherited
        protected = sum(x["protected"] > 0 for x in sample)
        safe = sum(x["safe"] > 0 for x in sample)
        # The safe tail is threshold minus estimated next prompt. Use actual
        # selected ranks as evidence, never the current depth as a high-water mark.
        tail = sum(
            x["safe"] > 0 and x["protected"] == 0 and x["loss"] <= 8192 - 1024
            for x in sample
        )
        regime = (
            "head"
            if protected >= 3
            else "mixed"
            if protected
            else "tail"
            if tail >= 2
            else "edge"
            if safe
            else "none"
        )
        events[k] = {
            "depth": depth,
            "loss": sum(loss) / 4,
            "spread": (max(loss) - min(loss)) / depth,
            "local": local,
            "shock": shock,
            "regime": regime,
            "cpu": loss,
            "phase": sum(x["phase"] in ("overflow", "hot") for x in sample),
        }
    return {"n": n, "policy": p, "events": events, "totals": values}


def strata(e, p, mode):
    impact = e["local"] if mode == "local" else e["shock"]
    level = int(impact > 0.1) + int(impact > 0.55)
    frac = e["loss"] / e["depth"]
    amount = 0 if not frac else 1 if frac < 0.3 else 2 if frac < 0.7 else 3
    base = f"{level}/{amount}/{int(e['spread'] > 0.25)}"
    kind = "tail" if p == "tlru" and mode != "generic" else "all"
    keys = [base, base + "/" + str(int(e["phase"] >= 2))]
    if kind == "tail":
        keys.append(base + "/T/" + e["regime"])
    else:
        keys.append(base + "/G")
    return keys


def fitted(cases):
    """Shrink historical probability and signed loss offsets by schedule regime."""
    tables = {}
    for mode in ("full", "local", "generic"):
        tab = defaultdict(lambda: [0.0, 0.0, 0.0])
        for x in cases:
            for e in x["events"].values():
                for key in strata(e, x["policy"], mode):
                    v = tab[key]
                    # Five overlapping quartets share a single case's weight.
                    v[0] += 0.2
                    v[1] += 0.2 * e["change"]
                    v[2] += 0.2 * e["delta"]
        tables[mode] = dict(tab)
    # Regress the residual of the robust total on safe-tail loss share.
    # One weight per workload, regardless of repeated measurements.
    pairs = defaultdict(list)
    for x in cases:
        if x["policy"] == "tlru":
            pairs[x["tag"]].append(
                (
                    tail_share(x),
                    (median(x["targets"]) - robust_center(x["totals"])) / x["n"],
                )
            )
    samples = [tuple(map(mean, zip(*group))) for group in pairs.values()]
    if samples:
        center, bias = map(mean, zip(*samples))
        slope = sum((x - center) * (y - bias) for x, y in samples) / (
            0.001 + sum((x - center) ** 2 for x, y in samples)
        )
        tables["tail"] = [center, bias * len(samples) / (len(samples) + 6), slope]
    return tables


def tail_share(x):
    return (
        sum(e["loss"] for e in x["events"].values() if e["regime"] == "tail") / x["n"]
    )


def robust_center(values):
    mid = median(values)
    mad = median(abs(x - mid) for x in values)
    bound = max(4096, 2.5 * mad)
    winsor = sum(max(mid - bound, min(mid + bound, x)) for x in values) / len(values)
    return 0.55 * mean(values) + 0.45 * winsor


def predict(x, model, mode="full"):
    p = x["policy"]
    vals = x["totals"]
    n = x["n"]
    base = robust_center(vals)
    table = mode if mode in ("generic", "local") else "full"
    probs = {}
    offset = 0.0
    variance = 0.0
    pressure = 0.0
    for k, e in x["events"].items():
        prob = 0.05
        shift = 0.0
        for key, prior in zip(strata(e, p, table), (18, 45, 35)):
            count, changes, delta = model[table].get(key, (0, 0, 0))
            prob = (changes + prior * prob) / (count + prior)
            shift = (delta + prior * shift) / (count + prior)
        probs[k] = prob
        offset += shift * e["depth"]
        variance += prob * (1 - prob) * e["depth"] ** 2
        pressure += e["loss"]
    scale = sqrt(
        (0.002 * n) ** 2
        + 0.12 * variance
        + 0.55 * pstdev(vals) ** 2
        + (0.039 * pressure) ** 2
    )
    correction = max(-0.004 * n, min(0.004 * n, offset)) * 0.1
    if p == "tlru" and mode not in ("generic", "no_tail"):
        center, bias, slope = model["tail"]
        limit = min(0.008, 0.2 * tail_share(x))
        correction += (
            max(-limit, min(limit, bias + (tail_share(x) - center) * slope)) * n
        )
    if mode == "plain":
        base = mean(vals)
    if mode == "center":
        correction = 0.0
    point = max(0, min(n, round(base + correction)))
    return {"point": point, "n": n, "scale": scale, "prob": probs, "offset": correction}


def interval(x, cal, fixed=False):
    half = ceil(cal["fixed"] * x["n"] if fixed else cal["q"] * x["scale"])
    p = x["point"]
    return [p, max(0, p - half), min(x["n"], p + half)]
