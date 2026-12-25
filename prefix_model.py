"""Cross-workload whole-prefix loss model. No GPU observations or workload IDs."""

from collections import defaultdict
from math import exp, log
from statistics import mean, median

from prefix_extract import CHUNK, REFRESH

TAIL = 0.05


def exposure(e, limit):
    # A competing request can change whether a waiting prefix gets refreshed
    # before the LRU sweep. Close to wrap, a small timing shift can skip a touch.
    if e["lost"] <= 0 or e["calls"] < REFRESH // 4:
        return "quiet"
    # One scheduler call either side of a refresh. A prefix touched
    # immediately on arrival is not waiting for a scheduling opportunity.
    edge = min(e["phase"], REFRESH - e["phase"]) <= 1 and e["lag"] > 0.05
    large = (
        e["hit"] >= limit / 2 and e["touches"] and e["first"] >= limit - CHUNK
    ) or (e["erased"] and not e["touches"] and e["lost"] >= limit)
    if edge and large:
        return "edge"
    return "sweep"


def bucket(events, limit):
    kinds = {exposure(e, limit) for e in events}
    return "edge" if "edge" in kinds else "sweep" if "sweep" in kinds else "quiet"


def fit(groups, waves):
    """How often does unanimous simulation hide the other state on another seed?
    Each source request contributes a total weight of one, regardless of seeds.
    """
    if len(groups) < 2:
        raise ValueError("need independent seed blocks")
    total = defaultdict(float)
    switched = defaultdict(float)
    for key, w in waves.items():
        for i, limit in enumerate(w["limits"]):
            if not limit:
                continue
            draws = [[row[key][i] for row in g["draws"]] for g in groups]
            misses = [sum(e["hit"] == 0 for e in x) for x in draws]
            n = sum(map(len, draws))
            for x, m in zip(draws, misses, strict=True):
                if m not in (0, len(x)):
                    continue
                kind = bucket(x, limit) + ("-miss" if m else "-hit")
                other = (sum(misses) - m) / (n - len(x))
                total[kind] += 1 / len(groups)
                switched[kind] += (1 - other if m else other) / len(groups)
    table = {}
    for zone in ["quiet", "sweep", "edge"]:
        for side in ["miss", "hit"]:
            k = zone + "-" + side
            # One prior request, with the Jeffreys estimate of the
            # unobserved state after three identical draws.
            table[k] = {
                "weight": total[k],
                "flips": switched[k],
                "p_flip": min(0.5, (0.125 + switched[k]) / (1 + total[k])),
            }
    return table


def probability(events, limit, model):
    n = len(events)
    m = sum(e["hit"] == 0 for e in events)
    if 0 < m < n:
        return (m + 0.5) / (n + 1)
    if all(not e["lost"] and not e["recent"] for e in events):
        return m / n
    kind = bucket(events, limit) + ("-miss" if m else "-hit")
    flip = model[kind]["p_flip"]
    return 1 - flip if m else flip


def weighted_median(values, weights):
    if len(values) != len(weights) or not weights or min(weights) <= 0:
        raise ValueError("invalid masses")
    half = sum(weights) / 2
    acc = 0
    ordered = sorted(zip(values, weights, strict=True))
    for j, (v, w) in enumerate(ordered):
        acc += w
        if abs(acc - half) < 1e-12:
            return (v + ordered[j + 1][0]) / 2
        if acc > half:
            return v
    raise ValueError("empty distribution")


def wave(samples, w, model):
    """Return whole-trajectory masses and interval components in tokens."""
    n = len(samples)
    totals = [sum(e["hit"] for e in x) for x in samples]
    logs = [[] for _ in samples]
    risks = []
    down = up = carry = 0
    partial = False
    for j, limit in enumerate(w["limits"]):
        if limit == 0:
            continue
        events = [x[j] for x in samples]
        counts = [e["hit"] for e in events]
        p = probability(events, limit, model)
        m = counts.count(0)
        zone = bucket(events, limit)
        risks.append(
            {"index": j, "available": limit, "zone": zone, "empirical": m / n, "p": p}
        )
        if m and m < n:
            for s, h in enumerate(counts):
                logs[s].append(
                    log((p if h == 0 else 1 - p) / (m / n if h == 0 else 1 - m / n))
                )
        # A switch may be absent from all three trajectories. Bound one
        # competing root at a time, never sum mutually exclusive miss events.
        if TAIL <= p <= 1 - TAIL and zone != "quiet":
            support = min(limit, max(max(counts), max(e["lost"] for e in events)))
            if m == 0:
                down = max(down, min(counts))
            if m == n:
                up = max(up, support)
            if zone == "edge" and m in (0, n):
                carry = max(carry, support)
        if len(set(counts)) > 1 or any(
            e["touches"]
            and e["lost"] > 0
            and e["calls"] >= REFRESH // 4
            and 0 < e["hit"] < limit
            and e["last_drop"] <= e["lag"]
            for e in events
        ):
            partial = True
    mass = [exp(mean(x)) if x else 1.0 for x in logs]
    return {
        "totals": totals,
        "mass": mass,
        "risks": risks,
        "down": down,
        "up": up,
        "carry": carry,
        "partial": partial,
    }


def predict(draws, waves, orders, model, arm="full"):
    if arm not in {"raw", "point", "chunks", "local", "full"}:
        raise ValueError(arm)
    if len(draws) != 3:
        raise ValueError("three complete simulation pairs expected")
    out = {}
    diagnostic = {}
    for k, groups in orders.items():
        keys = [f"{k}-{j + 1}" for j in range(len(groups))]
        records = [wave([d[key] for d in draws], waves[key], model) for key in keys]
        if arm in ("full", "local", "point"):
            for j, r in enumerate(records):
                if not j or not waves[keys[j]]["repeat"]:
                    continue
                prev = records[j - 1]
                if not any(0 < x["empirical"] < 1 for x in r["risks"]):
                    continue
                # Joint warm/cold reweighting preserves correlation. More
                # reuse after immediate repetition favors the surviving mode.
                weights = [
                    (x * y) ** 0.5 * max(CHUNK, b - a)
                    for a, b, x, y in zip(
                        prev["totals"],
                        r["totals"],
                        prev["mass"],
                        r["mass"],
                        strict=True,
                    )
                ]
                r["mass"] = prev["mass"] = weights
        carry = 0
        phase_risk = 0
        for key, r in zip(keys, records, strict=True):
            info = waves[key]
            totals = r["totals"]
            t = info["total"]
            point = (
                median(totals)
                if arm in ("raw", "chunks")
                else weighted_median(totals, r["mass"])
            )
            pad = 0
            if arm in ("chunks", "local", "full") and r["partial"]:
                # Each of the other three streams can shift one prefill chunk.
                pad = (len(groups[0]) - 1) * CHUNK
            down = up = 0
            if arm in ("local", "full"):
                down, up = r["down"], r["up"]
            incoming = phase_risk if info["repeat"] else carry
            if arm == "full" and incoming and (r["partial"] or info["repeat"]):
                # Charge one adjacent wave. On an immediate repeat, the
                # refresh counter can still carry the phase from earlier waves.
                unseen = max(0, incoming - (max(totals) - min(totals)))
                down = max(down, unseen)
                up = max(up, unseen)
            lo = max(0, min(totals) - max(pad, down))
            hi = min(sum(info["limits"]), max(totals) + max(pad, up))
            out[key] = {
                "point": 100 * point / t,
                "lower": 100 * lo / t,
                "upper": 100 * hi / t,
            }
            diagnostic[key] = {**r, "incoming": incoming, "pad": pad}
            carry = r["carry"]
            phase_risk = max(phase_risk, carry)
    return out, diagnostic
