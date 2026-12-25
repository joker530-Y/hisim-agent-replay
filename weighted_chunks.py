"""Post-blind experiment: outward rounding of transfer margins to prefill chunks.
Uses only simulated rates, manifest token counts, and a prior transfer margin.
Do not treat this as preregistered validation on the same sessions.
"""

import sys
from math import ceil
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from fit4060 import load, save
from weighted_study import load_locked, measures, summarize


def totals(manifest):
    return {
        f"{k}-{j + 1}": sum(sum(manifest["windows"][s]["inputs"]) for s in group)
        for k, order in manifest["orders"].items()
        for j, group in enumerate(order)
    }


def align(points, sizes, chunk, margin):
    if chunk <= 0 or margin < 0:
        raise ValueError("invalid chunk size or margin")
    result = {}
    for k, p in points.items():
        n = sizes[k]
        pad = chunk * ceil(round(margin * n / (100 * chunk), 10))
        lo, hi = [round(p[field] * n / 100) for field in ("lower", "upper")]
        result[k] = {
            "point": p["point"],
            "lower": 100 * max(0, lo - pad) / n,
            "upper": 100 * min(n, hi + pad) / n,
        }
    return result


def evaluate(root):
    plan, _, ref, groups = load_locked(root)
    margin = load(root / "transfer.json")["margin"]
    chunk = load(root / "81920/settings.json")["chunked_prefill_size"]
    sizes = totals(load(root / "manifest.json"))
    rows = []
    details = []
    for seed in plan["seeds"]:
        sim = load(root / str(seed) / "cpu-only.json")
        raw = sim["actual"]["weighted"]["predictions"]
        points = align(raw, sizes, chunk, margin)
        stats, waves = measures(points, ref, groups)
        rows.append(dict(seed=seed, draws=mean(sim["counts"].values()), **stats))
        details.extend(dict(seed=seed, **r) for r in waves)
    summary = summarize(rows)
    csv_write(root / "posthoc-seeds.csv", rows)
    csv_write(root / "posthoc-waves.csv", details)
    save(root / "posthoc.json", summary)
    print(summary)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
