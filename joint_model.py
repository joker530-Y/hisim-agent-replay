"""CPU scenario mixture with two-state branch persistence and signed uncertainty."""

from collections import defaultdict
from math import ceil, sqrt
from statistics import mean, median, pstdev

from fit4060 import load
from visibility_model import lcp

LOSS = 4096


def graph(nodes):
    by = {}
    before = {}
    ids = {}
    for node in nodes:
        if "turn" not in node:
            continue
        k = node["id"]
        sid = node["session"]
        ids[k] = node["input_ids"]
        j = before.get(sid)
        shared = min(len(ids[k]) - 1, lcp(ids[k], ids[j])) if j else 0
        by[k] = (j, shared)
        before[sid] = k
    return by


def trace(folder, links, cap, device="cpu"):
    info = load(folder / "settings.json")
    if info["device"] != device or info["max_total_num_tokens"] != cap:
        raise ValueError("settings drift")
    result = load(folder / "result.json")
    audit = load(folder / "audit.json")
    data = {r["id"]: r for r in result["timeline"] if "rid" in r}
    order = audit["first_step"]
    rank = {k: i for i, k in enumerate(order)}
    if set(links) != set(data) or set(rank) != set(data) or len(order) != len(data):
        raise ValueError("request mismatch")
    cumulative = [0]
    for k in order:
        r = data[k]
        cumulative.append(cumulative[-1] + r["prompt"] - r["hits"] + r["output"] - 1)
    states = {}
    for k, (j, depth) in links.items():
        r = data[k]
        if depth < LOSS:
            continue
        gap = rank[k] - rank[j] - 1
        pressure = (cumulative[rank[k]] - cumulative[rank[j] + 1] + depth) / cap
        phase = (
            "overlap"
            if gap < 0 or data[j]["end"] > r["start"]
            else "idle"
            if not gap
            else ("warm" if pressure < 0.65 else "hot" if pressure < 1 else "overflow")
        )
        loss = max(0, depth - r["hits"])
        states[k] = {
            "prev": j,
            "depth": depth,
            "loss": loss,
            "drop": int(loss >= LOSS),
            "phase": phase,
            "gap": gap,
            "rank": rank[k],
        }
    return {
        "states": states,
        "total": sum(r["hits"] for r in data.values()),
        "n": sum(r["prompt"] for r in data.values()),
        "time": result["elapsed"],
        "wall": audit["seconds"],
        "inputs": {k: [r["prompt"], r["digest"]] for k, r in data.items()},
    }


def prior(traces):
    counts = defaultdict(lambda: [0, 0])
    for t in traces:
        for r in t["states"].values():
            p = t["states"].get(r["prev"])
            last = p["drop"] if p else 2
            for phase in (r["phase"], "any"):
                key = f"{phase}/{last}"
                counts[key][0] += r["drop"]
                counts[key][1] += 1
    return dict(counts)


def transition(k, rows, phase, last, table):
    # Same-request conditional counts back off to a phase-specific CPU prior.
    if last is None:
        keys = [table.get(f"{phase}/{state}", [0, 0]) for state in (0, 1, 2)]
        hit, n = map(sum, zip(*keys))
    else:
        hit, n = table.get(f"{phase}/{last}", [0, 0])
    q = (hit + 1) / (n + 2)
    pos = 0.45 * q
    den = 0.45
    for t in rows:
        r = t["states"][k]
        prev = t["states"].get(r["prev"])
        state = prev["drop"] if prev else 2
        w = (1 if last is None or last == state else 0.24) * (
            1 if phase in ("any", r["phase"]) else 0.22
        )
        pos += w * r["drop"]
        den += w
    return pos / den


def rollout(rows, table, ordered, persistent=True):
    states = rows[0]["states"]
    probs = {}
    for k, r in states.items():
        # Integrate over complete scheduler orders, preserving state across turns.
        probs[k] = []
        for i, t in enumerate(rows):
            phase = t["states"][k]["phase"] if ordered else "any"
            prev = probs.get(r["prev"])
            if not persistent:
                p = transition(k, rows, phase, None, table)
            elif prev is None:
                p = transition(k, rows, phase, 2, table)
            else:
                p0 = transition(k, rows, phase, 0, table)
                p1 = transition(k, rows, phase, 1, table)
                p = (1 - prev[i]) * p0 + prev[i] * p1
            probs[k].append(p)
    return probs


def choose(rows):
    """Sequential stop rule. The first decision only observes three samples."""
    if len(rows) < 3:
        raise ValueError("three initial scenarios required")
    n = rows[0]["n"]
    for target in (3, 5):
        if len(rows) < target:
            return target
        seen = rows[:target]
        totals = [r["total"] for r in seen]
        changed = 0
        for k in seen[0]["states"]:
            if len({t["states"][k]["drop"] for t in seen}) > 1:
                changed += 1
        span = 100 * (max(totals) - min(totals)) / n
        if target == 3 and span < 0.35 and changed <= 2:
            return 3
        if target == 5 and (span >= 1.9 or changed >= 10):
            return 7
    return 5


def forecast(rows, table, method="joint"):
    if any(t["inputs"] != rows[0]["inputs"] for t in rows):
        raise ValueError("unpaired CPU samples")
    n = rows[0]["n"]
    totals = [t["total"] for t in rows]
    mid = median(totals)
    states = rows[0]["states"]
    raw = {k: mean(t["states"][k]["drop"] for t in rows) for k in states}
    q = rollout(rows, table, method in ("joint", "no_chain"), method != "no_chain")
    probs = {k: mean(ps) for k, ps in q.items()}
    offsets = [0.0] * len(rows)
    neg = pos = 0.0
    for k, r in states.items():
        v = [t["states"][k]["loss"] for t in rows]
        down = [x for x in v if x >= LOSS]
        keep = [x for x in v if x < LOSS]
        size = max(
            0,
            (mean(down) if down else min(r["depth"], 8192))
            - (mean(keep) if keep else 0),
        )
        for i, p in enumerate(q[k]):
            offsets[i] += (raw[k] - p) * size
        # Bernoulli lower and upper partial second moments around the mean.
        a = probs[k]
        neg += a * ((1 - a) * size) ** 2
        pos += (1 - a) * (a * size) ** 2
    limit = min(4096, (max(totals) - min(totals)) * 0.5)
    drift = max(-limit, min(limit, mean(offsets)))
    point = round(mid + 0.32 * (mean(totals) - mid) + 0.25 * drift)
    point = max(0, min(n, point))
    if method == "raw":
        point = int(mid)
        probs = raw
        neg = pos = 0
        offsets = [0.0] * len(rows)
        drift = 0
    delta = [v - point for v in totals]
    noise = pstdev(offsets)
    # One large missing prefix remains possible even with unanimous CPU ranks.
    baseline = 8192**2 + 0.15 * noise**2
    lower = sqrt(baseline + mean(min(d, 0) ** 2 for d in delta) + 0.5 * neg)
    upper = sqrt(baseline + mean(max(d, 0) ** 2 for d in delta) + 0.5 * pos)
    return {
        "point": point,
        "n": n,
        "lo_scale": lower,
        "hi_scale": upper,
        "prob": probs,
        "raw": raw,
        "offset": drift,
        "samples": len(rows),
    }


def quantile(a, q):
    rank = ceil((len(a) + 1) * q)
    if not 0 < rank <= len(a):
        raise ValueError("too few calibration trials")
    return sorted(a)[rank - 1]


def calibrate(dev, table):
    left = []
    right = []
    symmetric = []
    fixed = []
    scales = []
    for rows, targets in dev:
        x = forecast(rows[: min(choose(rows), len(rows))], table)
        for y in targets:
            scales.append((x["lo_scale"] / x["n"], x["hi_scale"] / x["n"]))
            err = y - x["point"]
            left.append(max(0, -err) / x["lo_scale"])
            right.append(max(0, err) / x["hi_scale"])
            symmetric.append(abs(err) / mean([x["lo_scale"], x["hi_scale"]]))
            fixed.append(100 * abs(err) / x["n"])
    # Allocate the 5% miss budget using development labels only.
    a, b = map(mean, zip(*scales))
    candidates = []
    for i in range(2, 9):
        alpha = i / 200
        lo = quantile(left, 1 - alpha)
        hi = quantile(right, (190 + i) / 200)
        candidates.append((a * lo + b * hi, lo, hi, alpha))
    _, lower, upper, alpha = min(candidates)
    return {
        "lower": lower,
        "upper": upper,
        "alpha_left": alpha,
        "sym": quantile(symmetric, 0.95),
        "constant": quantile(fixed, 0.95),
    }


def interval(x, cal, mode="asym"):
    if mode == "asym":
        lower = x["lo_scale"] * cal["lower"]
        upper = x["hi_scale"] * cal["upper"]
    elif mode == "sym":
        lower = upper = cal["sym"] * mean([x["lo_scale"], x["hi_scale"]])
    elif mode == "constant":
        lower = upper = cal["constant"] * x["n"] / 100
    else:
        raise ValueError(mode)
    p = x["point"]
    return [p, max(0, p - ceil(lower)), min(x["n"], p + ceil(upper))]
