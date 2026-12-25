"""Fit only on independent synthetic GPU and HiSim bursts."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

from fit4060 import load, phase, samples, save


def observations(path, device):
    groups = load(path / "training.json")
    ids = {r for g in groups for r in g["ids"]}
    if len(ids) != 24 or len(groups) != 12:
        raise ValueError("incomplete profile")
    with (path / (device + ".events")).open() as f:
        return list(samples(f, ids))


def fit(src, cost, feedback=False):
    table = load(src / "full-table.json")
    overhead = defaultdict(list)
    for shape, t in observations(cost, "sim"):
        k = json.dumps(shape)
        if k in table:
            overhead[phase(shape)].append(t - table[k])
    if len(overhead["decode"]) < 300 or len(overhead["prefill"]) < 50:
        raise ValueError("too few exact lookup samples")
    full = defaultdict(list)
    dec = defaultdict(list)
    tails = defaultdict(list)
    mixed = []
    for shape, t in observations(src, "gpu"):
        if phase(shape) == "decode":
            dec[len(shape)].append(t)
        elif len(shape) > 1:
            mixed.append((shape, t))
        else:
            x, y = shape[0]
            if x == 2048:
                full[y].append(t)
            else:
                tails[x, y].append(t)
    # Positive host scheduling stalls can accumulate across consecutive
    # prefill chunks. Use a warm lower quartile in feedback mode.
    points = [
        (
            y,
            quantiles(ts, method="inclusive")[0]
            if feedback and len(ts) > 1
            else median(ts),
        )
        for y, ts in full.items()
    ]
    # Robust slope on long baselines to reduce OS jitter.
    slope = median(
        (b - a) / (v - u) for u, a in points for v, b in points if v - u >= 8192
    )
    base = median(t - slope * y for y, t in points)
    tail = median(
        (median(ts) - (base + slope * y) * x / 2048) / (1 - x / 2048)
        for (x, y), ts in tails.items()
    )
    mix = median(
        t - sum((base + slope * y) * x / 2048 for x, y in shape) for shape, t in mixed
    )
    cpu = median(overhead["decode"])
    return {
        "feedback": feedback,
        "base": base,
        "slope": slope,
        "tail": max(0, tail),
        "mixed": max(0, mix),
        "minimum": 0.001,
        "prefill_cost": median(overhead["prefill"]),
        "decode_cost": cpu,
        "decode": [max(0.001, median(dec[i]) - cpu) for i in range(1, 5)],
        "counts": {k: len(v) for k, v in overhead.items()},
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    feedback = "--feedback" in sys.argv[2:]
    model = fit(Path("runs/calibration-nXX5"), folder / "cost", feedback)
    print(model)
    save(folder / ("feedback.json" if feedback else "model.json"), model)
