"""Discrete prefix survival and correlated hit-rate forecasts from CPU events alone."""

from collections import Counter, defaultdict
from math import ceil
from statistics import mean, median

from blind_report import trace_windows
from fit4060 import load
from visibility_model import lcp


def prefix_cuts(depth, ceiling, events, lag=0.18):
    """Trace contiguous eviction depths backward. Reject unrelated or stale branches."""
    out = []
    if depth >= ceiling:
        return out
    for age, before, after in reversed(events):
        if age > lag:
            break
        if age >= 0 and after == depth and before > after:
            depth = min(before, ceiling)
            out.append(depth)
            if depth == ceiling:
                break
    return out


def history(folder, nodes):
    if load(folder / "settings.json")["device"] != "cpu":
        raise ValueError("CPU inputs only")
    by = {n["id"]: n["input_ids"] for n in nodes if "input_ids" in n}
    entries = {
        r["rid"]: r for r in load(folder / "result.json")["timeline"] if "rid" in r
    }
    (events,) = trace_windows(folder, "sim", ["A"])
    last = {}
    first = set()
    cuts = defaultdict(list)
    seen = defaultdict(list)
    output = {}
    for e in events:
        kind = e["event"]
        if kind == "match" and e["rid"] in entries:
            last[e["rid"]] = e
        if kind == "evict":
            cuts[e["tag"]].append((e["t"], e["depth"], e["depth"] - e["size"]))
        if kind != "step":
            continue
        for rid in e["rids"]:
            if rid in first:
                continue
            first.add(rid)
            row = entries[rid]
            k = row["id"]
            m = last[rid]
            tag = m["tag"]
            if row["hits"] != m["hit"] or by[k][0] != tag:
                raise ValueError("unpaired match")
            potential = max([0] + [lcp(by[k], by[j]) for j in seen[tag]])
            ceiling = min(len(by[k]) - 1, max(potential, m["hit"]))
            ev = [
                (m["t"] - t, a, b) for t, a, b in cuts[tag] if 0 <= m["t"] - t <= 0.18
            ]
            out = prefix_cuts(m["hit"], ceiling, ev)
            output[k] = {
                "hits": m["hit"],
                "limit": ceiling,
                "cuts": out,
                "prompt": row["prompt"],
                "digest": row["digest"],
            }
        for rid in e["rids"]:
            k = entries[rid]["id"]
            tag = by[k][0]
            if k not in seen[tag]:
                seen[tag].append(k)
    if set(output) != set(by):
        raise ValueError("missing prefills")
    return output


def quantile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError("invalid quantile")
    return sorted(values)[max(0, ceil(q * len(values)) - 1)]


def discrete(values):
    n = len(values)
    return [[x, c / n] for x, c in sorted(Counter(values).items())]


def estimate(hist):
    """Keep scenario correlations by summing within a run before taking quantiles."""
    keys = list(hist[0])
    if any(set(h) != set(keys) for h in hist):
        raise ValueError("different requests")
    inputs = {k: [hist[0][k]["digest"], hist[0][k]["prompt"]] for k in keys}
    if any([h[k]["digest"], h[k]["prompt"]] != inputs[k] for h in hist for k in keys):
        raise ValueError("changed request")
    n = sum(pair[1] for pair in inputs.values())
    s = len(hist)
    scenarios = [0] * s
    raw = [0] * s
    binary = {}
    partial = {}
    adjusted = {}
    mass = {}
    for k in keys:
        v = [h[k]["hits"] for h in hist]
        full = max(h[k]["limit"] for h in hist)
        # A partial prefix is observable even when a full-hit classifier says miss.
        binary[k] = full if sum(a == full for a in v) > s / 2 else 0
        partial[k] = int(median(v))
        alts = []
        for i, h in enumerate(hist):
            x = h[k]
            # A nearby eviction may shift one boundary. Only credit a depth
            # that survives in a second simulated schedule. Preserve exact consensus.
            alt = max([x["hits"]] + [d for d in x["cuts"] if d <= max(v)])
            probability = sum(a >= alt for a in v) / s
            result = round(x["hits"] + (alt - x["hits"]) * probability * 0.5)
            alts.append(result)
            raw[i] += x["hits"]
            scenarios[i] += result
        adjusted[k] = int(median(alts))
        mass[k] = {
            "depth": full,
            "observed": discrete(v),
            "forecast": discrete(alts),
            "partial": mean(0 < x < full for x in alts),
            "full": mean(x == full for x in alts) if full else None,
            "lo": min(alts),
            "hi": max(alts),
            "cuts": sum(bool(h[k]["cuts"]) for h in hist),
        }
    # Choose a joint point without reassigning a miss from one sibling to another.
    point = int(median(scenarios))
    totals = {
        "first": raw[0],
        "binary": sum(binary.values()),
        "partial": sum(partial.values()),
        "empirical": int(median(raw)),
        "survival": sum(adjusted.values()),
        "full": point,
    }
    return {
        "n": n,
        "inputs": inputs,
        "mass": mass,
        "totals": totals,
        "point": point,
        "binary": binary,
        "partial": partial,
        "adjusted": adjusted,
        "raw": raw,
        "scenarios": scenarios,
        "pmf": discrete(scenarios),
        "lo": quantile(scenarios, 0.05),
        "hi": quantile(scenarios, 0.95),
    }


def interval(x, margin):
    # The widening is expressed in hit-rate percentage points, fixed before scoring.
    n = x["n"]
    pad = ceil(n * margin / 100)
    return [max(0, x["lo"] - pad), min(n, x["hi"] + pad)]


def calibrate(residuals):
    """Block maximum scores from a separate workload, finite-sample rank."""
    rank = ceil(0.9 * (len(residuals) + 1))
    if rank > len(residuals):
        raise ValueError("need at least nine calibration blocks")
    return sorted(residuals)[rank - 1]
