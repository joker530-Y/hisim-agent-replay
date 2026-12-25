"""Compare failing cases, verify paired references and report timing residuals."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from align_eviction import align
from fit4060 import load, phase, samples, save
from fit_eviction import observations
from holdout_report import CAPS, metrics
from stress import compare

TARGETS = [(49152, 4), (49152, 5), (49152, 6), (81920, 9)]


def errors(ref, candidate):
    # Compare medians per shape, weighted by its number of occurrences on GPU.
    a = defaultdict(list)
    b = defaultdict(list)
    for rows, d in [(ref, a), (candidate, b)]:
        for shape, t in rows:
            d[tuple(map(tuple, shape))].append(t)
    stats = {}
    for kind in ["prefill", "decode"]:
        deltas = [
            abs(median(a[k]) - median(b[k])) * 1000
            for k in a.keys() & b.keys()
            if phase(k) == kind
            for _ in a[k]
        ]
        stats[kind] = {
            "common_steps": len(deltas),
            "median_ms": median(deltas),
            "mean_ms": mean(deltas),
        }
    return stats


def profile_error(exp):
    ref = observations(Path("runs/calibration-nXX5"), "gpu")
    results = {}
    for key, dir_ in [("control", "cost"), ("sim", "validation/cost")]:
        sim = observations(exp / dir_, "sim")
        if [s for s, t in sim] != [s for s, t in ref]:
            results[key] = errors(ref, sim)
            continue
        results[key] = {}
        for kind in ["prefill", "decode"]:
            diffs = [
                1000 * abs(x - y)
                for (s, x), (_, y) in zip(ref, sim, strict=True)
                if phase(s) == kind
            ]
            results[key][kind] = {
                "paired": len(diffs),
                "median_ms": median(diffs),
                "mean_ms": mean(diffs),
            }
    return results


def evaluation_timing(folder):
    series = {}
    for backend in ["gpu", "control", "sim"]:
        ids = {
            r["rid"]
            for j in range(11)
            for r in load(folder / f"{j}-{backend}.json")["rows"]
        }
        with (folder / f"{backend}.events").open() as f:
            series[backend] = list(samples(f, ids))
    return {k: errors(series["gpu"], series[k]) for k in ("control", "sim")}


def main(exp):
    src = Path("runs/holdout-GXn6ln")
    paired = exp / "paired"
    reference = load(src / "manifest.json")
    all_runs = {}
    for name, p, k, caps in [
        ("original", src, "sim", CAPS),
        ("repeat", exp / "repeat", "sim", CAPS[:2]),
        ("control", paired, "control", CAPS),
        ("optimized", paired, "sim", CAPS),
        ("feedback-alignment", exp / "feedback", "sim", CAPS),
    ]:
        if load(p / "manifest.json") != reference:
            raise ValueError("manifest mismatch")
        entries = {}
        for cap in caps:
            folder = p / str(cap)
            entries[cap] = align(folder, k)
            for j in range(len(entries[cap])):

                def payload(root, index=j, capacity=cap):
                    return [
                        (r["digest"], r["gap"])
                        for r in load(root / str(capacity) / f"{index}-gpu.json")[
                            "rows"
                        ]
                    ]

                if payload(src) != payload(p):
                    raise ValueError("changed replay")
        save(exp / f"{name}.json", entries)
        all_runs[name] = entries
    focus = {}
    for cap, batch in TARGETS:
        row = {}
        for name, entries in all_runs.items():
            entry = entries[cap][batch - 1]
            row[name] = {
                k: entry[k]
                for k in [
                    "gpu_hits",
                    "sim_hits",
                    "error_pp",
                    "weighted_request_error_pp",
                    "first",
                    "differences",
                ]
            }
        focus[f"{cap}-{batch}"] = row
    totals = {}
    for name, entries in all_runs.items():
        totals[name] = {str(c): metrics(v) for c, v in entries.items()}
        if name != "repeat":
            totals[name]["all"] = metrics(
                [item for group in entries.values() for item in group]
            )
    cross = {}
    for name, root in [("original", src), ("repeat", exp / "repeat")]:
        rows = []
        for cap, waves in all_runs[name].items():
            subset = []
            for j, w in enumerate(waves):
                sim = load(exp / "feedback" / str(cap) / f"{j}-sim.json")
                gpu = load(root / str(cap) / f"{j}-gpu.json")
                gpu["evicted"] = w["gpu_evicted"]
                subset.append(compare(sim, gpu))
            cross[f"{name}-{cap}"] = metrics(subset)
            rows.extend(subset)
        cross[name] = metrics(rows)
    save(
        exp / "comparison.json",
        {
            "cross_reference": cross,
            "totals": totals,
            "focus": focus,
            "synthetic": profile_error(exp),
            "timing": {str(cap): evaluation_timing(paired / str(cap)) for cap in CAPS},
        },
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
