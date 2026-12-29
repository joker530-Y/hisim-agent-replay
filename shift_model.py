"""Transport historical residuals using the distribution of CPU cache states."""

from math import ceil, exp, sqrt
from statistics import mean

from prop_model import describe, predict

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


def distribution(x):
    """Depth-weighted joint histogram: pressure x residual loss x instability."""
    hist = [0.0] * 18
    for e in x["events"].values():
        pressure = int(e["phase"] >= 1) + int(e["phase"] >= 3)
        lost = e["loss"] / e["depth"]
        severity = int(lost > 0.02) + int(lost > 0.5)
        unstable = int(e["spread"] >= 0.25 or e["shock"] >= 0.65)
        hist[pressure * 6 + severity * 2 + unstable] += e["depth"]
    mass = sum(hist)
    if not mass:
        raise ValueError("no comparable prefixes")
    return [v / mass for v in hist]


def distance(a, b):
    return sqrt(sum((sqrt(x) - sqrt(y)) ** 2 for x, y in zip(a, b, strict=True)) / 2)


def transfer(hist, p, bank, local=True):
    distances = [distance(hist, b["hist"]) for b in bank]
    weights = [
        (1.0 if b["policy"] == p else 0.15)
        * (exp(-0.5 * (d / 0.16) ** 2) if local else 1.0)
        for b, d in zip(bank, distances)
    ]
    den = sum(weights)
    closest = min(distances)
    # Effective information saturates. Unsupported states shrink to no point correction.
    bias = sum(w * b["bias"] for b, w in zip(bank, weights)) / (den + 2.0)
    if local:
        bias -= mean(b["bias"] for b in bank if b["policy"] == p) * den / (den + 2.0)
    ratio = (2 + sum(w * b["scale"] for b, w in zip(bank, weights))) / (2 + den)
    uncertainty = min(1.6, max(0.78, sqrt(ratio))) * (
        1 + min(0.6, max(0, closest - 0.20) * 1.8) if local else 1.0
    )
    return bias, uncertainty, closest, den


def adjust(base, delta):
    n = base["n"]
    bound = min(0.006 * n, 0.55 * base["scale"])
    return min(
        n, max(0, round(base["point"] + max(-bound, min(bound, delta * base["scale"]))))
    )


def candidates(rows, policy, model, controls=True):
    x = describe(rows, policy)
    base = predict(x, model["tables"])
    hist = distribution(x)
    shift, factor, d, den = transfer(hist, policy, model["bank"])
    n = base["n"]
    point = adjust(base, shift * model["gains"][policy])
    cal = model["cal"]
    radius = base["scale"] * cal["q"]

    def bounds(p, r):
        w = ceil(r)
        return [p, max(0, p - w), min(n, p + w)]

    bands = {"transfer": bounds(point, radius * factor)}
    if controls:
        unweighted, global_scale, _, _ = transfer(hist, policy, model["bank"], False)
        bands.update(
            base=bounds(base["point"], base["scale"] * cal["old_q"]),
            ungated=bounds(adjust(base, shift), radius * factor),
            no_bias=bounds(base["point"], radius * factor),
            no_scale=bounds(point, radius),
            global_pool=bounds(adjust(base, unweighted), radius * global_scale),
            constant=bounds(point, cal["constant"] * n),
            mean=bounds(round(mean(x["totals"])), radius * factor),
        )
        bands["global"] = bands.pop("global_pool")
    return {
        "n": n,
        "methods": bands,
        "distance": d,
        "weight": den,
        "shift_pp": 100 * (point - base["point"]) / n,
        "scale": factor,
    }
