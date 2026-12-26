"""Cache-cut hazards and prediction intervals. Inference needs CPU observations only."""

import itertools
from collections import defaultdict
from math import ceil, sqrt
from statistics import mean, median, pstdev

from blind_report import trace_windows
from fit4060 import load
from visibility_model import lcp

BURST = 8192


def chain(depth, limit, removed, last_use):
    """Follow compatible cuts in reverse. Multiple leaves may share a radix tag."""
    top = depth
    for i, before, after in reversed(removed):
        if i <= last_use:
            break
        if after == top and before > after:
            top = min(before, limit)
            if top >= limit:
                break
    return max(0, top - depth)


def prefixes(ids):
    # LCP of two sorted strings is the minimum adjacent LCP in between.
    order = sorted(ids, key=ids.get)
    adjacent = [lcp(ids[a], ids[b]) for a, b in itertools.pairwise(order)]
    common = defaultdict(dict)
    for i, k in enumerate(order):
        size = len(ids[k])
        for j in range(i + 1, len(order)):
            size = min(size, adjacent[j - 1])
            if not size:
                break
            common[k][order[j]] = common[order[j]][k] = size
    return common


def observe(folder, mode, nodes):
    if mode not in ("sim", "gpu") or load(folder / "settings.json")["device"] != (
        "cpu" if mode == "sim" else "cuda"
    ):
        raise ValueError("wrong device")
    by = {r["rid"]: r for r in load(folder / "result.json")["timeline"] if "rid" in r}
    ids = {n["id"]: n["input_ids"] for n in nodes if "input_ids" in n}
    common = prefixes(ids)
    (events,) = trace_windows(folder, mode, ["A"])
    cuts = defaultdict(list)
    done = defaultdict(list)
    match = {}
    out = {}
    for i, e in enumerate(events):
        if e["event"] == "match" and e["rid"] in by:
            match[e["rid"]] = (i, e)
        if e["event"] == "evict":
            cuts[e["tag"]].append((i, e["depth"], e["depth"] - e["size"]))
        if e["event"] != "step":
            continue
        for rid in e["rids"]:
            r = by[rid]
            k = r["id"]
            if k in out:
                continue
            tag = ids[k][0]
            pos, m = match[rid]
            if m["tag"] != tag or m["hit"] != r["hits"]:
                raise ValueError("match drift")
            # Most recent complete source among ties. Do not credit unfinished chunks.
            limit, last = max(
                (
                    (min(len(ids[k]) - 1, common[k][j]), idx)
                    for j, idx in done[tag]
                    if idx < pos
                ),
                default=(0, -1),
            )
            loss = chain(r["hits"], limit, [c for c in cuts[tag] if c[0] < pos], last)
            out[k] = {
                "hits": r["hits"],
                "limit": limit,
                "loss": loss,
                "event": int(loss >= BURST),
                "digest": r["digest"],
                "prompt": r["prompt"],
            }
        for rid, (n, base) in zip(e["rids"], e["shape"], strict=True):
            k = by[rid]["id"]
            if base < len(ids[k]) <= base + n:
                done[ids[k][0]].append((k, i))
    if set(out) != set(ids):
        raise ValueError("incomplete trace")
    return out


def features(hist):
    if len(hist) < 3:
        raise ValueError("need at least three CPU samples")
    inputs = {k: [r["digest"], r["prompt"]] for k, r in hist[0].items()}
    if any(
        inputs != {k: [r["digest"], r["prompt"]] for k, r in h.items()} for h in hist
    ):
        raise ValueError("input drift")
    records = {}
    for k in inputs:
        rows = [h[k] for h in hist]
        values = [r["hits"] for r in rows]
        losses = [r["loss"] for r in rows]
        high = max(r["limit"] for r in rows)
        risk = mean(r["event"] for r in rows)
        # A near loss or volatile prefix is evidence even without an observed tail.
        if high < BURST:
            bucket = "short"
        elif not risk:
            bucket = (
                "near"
                if max(losses) >= BURST // 2 or max(values) - min(values) >= BURST // 2
                else "quiet"
            )
        else:
            bucket = "rare" if risk < 0.5 else "often" if risk < 1 else "always"
        size = mean([v for v in losses if v >= BURST] or [min(high, BURST * 1.5)])
        records[k] = {
            "raw": risk,
            "bucket": bucket,
            "size": size,
            "losses": losses,
            "hits": values,
        }
    return {
        "inputs": inputs,
        "risk": records,
        "n": sum(v[1] for v in inputs.values()),
        "totals": [sum(r["hits"] for r in h.values()) for h in hist],
    }


def fit_risk(pairs):
    counts = defaultdict(lambda: [0, 0])
    for features_, labels in pairs:
        for k, r in features_["risk"].items():
            b = counts[r["bucket"]]
            b[0] += sum(label[k]["event"] for label in labels)
            b[1] += len(labels)
    return dict(counts)


def probability(record, model, n):
    if record["bucket"] == "short":
        return 0.0
    hits, count = model.get(record["bucket"], [0, 0])
    prior = (hits + 0.5) / (count + 1)
    weight = min(3.0, count / 12)
    return (n * record["raw"] + prior * weight) / (n + weight)


def predict(x, model):
    n = x["n"]
    totals = x["totals"]
    probs = {}
    shift = var = 0.0
    for k, r in x["risk"].items():
        p = probability(r, model, len(totals))
        probs[k] = p
        shift += (r["raw"] - p) * r["size"]
        var += p * (1 - p) * r["size"] ** 2
    # Shrink point correction to avoid applying a full expected loss to a median.
    center = median(totals)
    point = round(max(0, min(n, center + 0.25 * max(-BURST, min(BURST, shift)))))
    spread = pstdev(totals)
    base = sqrt(BURST**2 + spread**2)
    scale = sqrt(base**2 + var * 0.5)
    return {
        "point": point,
        "center": center,
        "scale": scale,
        "base": base,
        "prob": probs,
        "sigma": sqrt(var),
        "n": n,
    }


def quantile95(scores):
    rank = ceil((len(scores) + 1) * 0.95)
    if rank > len(scores):
        raise ValueError("insufficient calibration scores")
    return sorted(scores)[rank - 1]


def calibrate(pairs, model):
    errors = defaultdict(list)
    for x, labels in pairs:
        pred = predict(x, model)
        for y in labels:
            hits = sum(r["hits"] for r in y.values())
            residual = abs(pred["point"] - hits)
            errors["constant"].append(residual * 100 / x["n"])
            errors["adaptive"].append(abs(pred["center"] - hits) / pred["base"])
            errors["full"].append(residual / pred["scale"])
    return {k: quantile95(v) for k, v in errors.items()}


def bands(pred, q):
    n = pred["n"]
    out = {}
    for method, scale in [
        ("constant", n / 100),
        ("adaptive", pred["base"]),
        ("full", pred["scale"]),
    ]:
        center = pred["center"] if method == "adaptive" else pred["point"]
        d = ceil(q[method] * scale)
        out[method] = [center, max(0, center - d), min(n, center + d)]
    return out
