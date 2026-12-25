"""Empirical prefix survival, preserving dependence via complete simulated trajectories."""

import json
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median

from blind_trial import check
from fit4060 import load, save
from holdout import plans

ARMS = ("baseline", "jitter", "history", "survival", "combined")


def reusable_limits(order, data):
    # Compute physical prefix limits without consulting measured hits. Keys
    # use disjoint first tokens by conversation, so no cross-session sharing.
    previous = defaultdict(list)
    waves = []
    for group in order:
        limits = []
        for slot in group:
            for spec, body in data[slot]:
                ids = json.loads(body)["input_ids"]
                best = 0
                for old in previous[slot]:
                    n = next(
                        (i for i, (x, y) in enumerate(zip(old, ids)) if x != y),
                        min(len(old), len(ids)),
                    )
                    best = max(n, best)
                previous[slot].append(ids)
                # SGLang retains one input token for the forward pass.
                limits.append(min(len(ids) - 1, best))
        waves.append(limits)
    return waves


def posterior(arm, base, draws, history):
    # One prior effective run, regardless of MC count. A historical observation
    # has weight one. Never treat twelve synthetic draws as twelve GPU trials.
    if arm == "baseline":
        return [base]
    if arm == "jitter":
        return draws
    if arm == "history":
        return history
    if arm == "survival":
        return [base] + history
    if arm == "combined":
        return draws + history * len(draws)
    raise ValueError(arm)


def pct(row, total):
    return 100 * sum(row) / total


def interval(values, level):
    ordered = sorted(values)
    k = int(round((1 - level) / 2 * len(ordered), 10))
    return ordered[k], ordered[-1 - k]


def forecast(sample, total, limits, level):
    values = [pct(row, total) for row in sample]
    lo, hi = interval(values, level)
    risk = []
    for limit, counts in zip(limits, zip(*sample, strict=True), strict=True):
        if min(counts) < 0 or max(counts) > limit:
            raise ValueError((limit, counts))
        # Full token-level survival P(H>=k) is derived from this discrete PMF.
        pmf = {str(k): v / len(counts) for k, v in sorted(Counter(counts).items())}
        risk.append(
            {
                "available": limit,
                "pmf": pmf,
                "expected": mean(counts),
                "loss": 1 - pmf.get(str(limit), 0) if limit else None,
                "miss": pmf.get("0", 0) if limit else None,
            }
        )
    # Median of aggregate hits, not sum of marginal quantiles.
    return {
        "point": median(values),
        "expected": mean(values),
        "lo": lo,
        "hi": hi,
        "risk": risk,
    }


def margin(scores, level):
    rank = ceil((len(scores) + 1) * level)
    if rank > len(scores):
        raise ValueError("too few calibration waves")
    return sorted(scores)[rank - 1]


def predict(out):
    config = load(out / "plan.json")
    level = config["target"]
    src = Path(config["source"])
    check(src)
    m = load(src / "manifest.json")
    data = plans(m)
    predictions = {}
    scores = defaultdict(list)
    for order, groups in m["orders"].items():
        limits = reusable_limits(groups, data)
        for j, group in enumerate(groups):
            key = f"{order}-{j + 1}"
            specs = [s for i in group for s, _ in data[i]]
            total = sum(r["prompt"] for r in specs)

            def read_hits(path, expected=specs):
                rows = load(path)["rows"]
                for r, s in zip(rows, expected, strict=True):
                    if any(s[k] != r[k] for k in s):
                        raise ValueError(path)
                return [r["hits"] for r in rows]

            hist = [
                read_hits(src / "81920" / t / f"{j}-gpu.json")
                for t in config["calibration"]
                if t[0] == order
            ]
            base = read_hits(out / "base" / f"{order}0" / f"{j}.json")
            draws = [
                read_hits(
                    out
                    / str(config["workers"][i % len(config["workers"])])
                    / f"{order}{i + 1:02}"
                    / f"{j}.json"
                )
                for i in range(config["draws"])
            ]
            pred = {}
            for arm in ARMS:
                pred[arm] = forecast(
                    posterior(arm, base, draws, hist), total, limits[j], level
                )
                # Leave out each historical GPU pass before computing its residual.
                for idx, h in enumerate(hist):
                    train = hist[:idx] + hist[idx + 1 :]
                    support = posterior(arm, base, draws, train)
                    lo, hi = interval([pct(x, total) for x in support], level)
                    actual = pct(h, total)
                    scores[arm].append(max(lo - actual, actual - hi, 0))
            predictions[key] = {
                "specs": specs,
                "total": total,
                "max_pct": pct(limits[j], total),
                "arms": pred,
                "jitter_pct": [pct(row, total) for row in draws],
            }
    widths = {arm: margin(v, level) for arm, v in scores.items()}
    for wave in predictions.values():
        for arm, est in wave["arms"].items():
            est["lower"] = max(0, est["lo"] - widths[arm])
            est["upper"] = min(wave["max_pct"], est["hi"] + widths[arm])
    save(
        out / "predictions.json",
        {"level": level, "margin": widths, "waves": predictions},
    )
    return widths


if __name__ == "__main__":
    print(predict(Path(sys.argv[1])))
