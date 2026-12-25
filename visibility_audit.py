"""Post-test diagnostics, independent of the locked forecast and its scoring."""

import sys
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from complex_score import read
from fit4060 import load, save
from visibility_predict import grid, verify_predictions


def upper_bound(totals, n, threshold):
    # Each observed total defines a closed interval of acceptable integer forecasts.
    # Some optimum is at the left endpoint of one such interval.
    radius = int(n * threshold / 100)
    return max(sum(abs(v - (a - radius)) <= radius for v in totals) for a in totals)


def audit(root):
    verify_predictions(root)
    cells = []
    timings = []
    for tag in ["fork", "join"]:
        folder = root / tag
        nodes = load(folder / "nodes.json")
        limit = load(folder / "protocol.json")["limit"]
        predictions = load(folder / "predictions.json")
        for p, c in grid():
            pred = predictions[f"{p}-{c}"]
            totals = []
            for mode in ("sim", "gpu"):
                for i in range(1, 4):
                    path = folder / mode / str(i) / p / str(c)
                    cfg, t, extra = read(path, mode, nodes, limit, p)
                    if cfg["max_total_num_tokens"] != c:
                        raise ValueError("cap mismatch")
                    if {r["id"]: [r["digest"], r["prompt"]] for r in t["rows"]} != pred[
                        "inputs"
                    ]:
                        raise ValueError("input mismatch")
                    if mode == "gpu":
                        totals.append(sum(r["hits"] for r in t["rows"]))
                    timings.append(
                        {
                            "tag": tag,
                            "policy": p,
                            "cap": c,
                            "mode": mode,
                            "rep": i,
                            **{k.removeprefix(mode + "_"): v for k, v in extra.items()},
                        }
                    )
            n = sum(a[1] for a in pred["inputs"].values())
            full = pred["plans"]["full"]
            raw = pred["plans"]["median"]
            shared = pred["plans"]["shared_chunk"]
            cells.append(
                {
                    "tag": tag,
                    "policy": p,
                    "cap": c,
                    "n": n,
                    "forecast": sum(full.values()),
                    "gpu1": totals[0],
                    "gpu2": totals[1],
                    "gpu3": totals[2],
                    "best05": upper_bound(totals, n, 0.5),
                    "best08": upper_bound(totals, n, 0.8),
                    "minimax": 100 * ((max(totals) - min(totals) + 1) // 2) / n,
                    "parent_changes": sum(full[k] != shared[k] for k in full),
                    "changes": sum(full[k] != raw[k] for k in full),
                    "mae": 100 * mean(abs(sum(full.values()) - x) for x in totals) / n,
                }
            )
    csv_write(root / "cells.csv", cells)
    csv_write(root / "timing.csv", timings)
    stats = {
        k: sum(x[k] for x in cells)
        for k in ["best05", "best08", "parent_changes", "changes"]
    }
    stats["minimax"] = max(x["minimax"] for x in cells)
    for mode in ("sim", "gpu"):
        rs = [x for x in timings if x["mode"] == mode]
        stats[mode] = {
            k: [min(x[k] for x in rs), mean(x[k] for x in rs), max(x[k] for x in rs)]
            for k in (
                "peak",
                "batch",
                "same_pairs",
                "sibling_pairs",
                "evicted",
                "elapsed",
                "wall",
            )
        }
    save(root / "audit.json", stats)
    print(stats)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
