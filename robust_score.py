"""Offline scoring only. Absolute errors are formed before averaging over repeats."""

import csv
import json
import sys
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean, median, stdev

from blind_report import csv_write
from blind_trial import digest
from fit4060 import load, save
from matrix_score import score_cell, score_counts, verify
from robust_plan import CAPS, POLICIES, ROUNDS, TAGS, schedule


def summary(rows):
    by_policy = {
        p: mean(r["error_pp"] for r in rows if r["policy"] == p) for p in POLICIES
    }
    avg = mean(r["error_pp"] for r in rows)
    high = max(r["error_pp"] for r in rows)
    n = len(rows)
    passes = sum(r["error_pp"] <= 1 for r in rows)
    return {
        "n": n,
        "mean_pp": avg,
        "per_policy_pp": by_policy,
        "per_capacity_pp": {
            c: mean(r["error_pp"] for r in rows if r["cap"] == c) for c in CAPS
        },
        "worst_pp": high,
        "worst": [
            [r["round"], r["load"], r["policy"], r["cap"]]
            for r in rows
            if r["error_pp"] == high
        ],
        "pass_count": passes,
        "pass_rate": passes / n,
        "within_03": sum(r["error_pp"] <= 0.3 for r in rows),
        "within_05": sum(r["error_pp"] <= 0.5 for r in rows),
        "all_goals": avg <= 0.3
        and max(by_policy.values()) <= 0.5
        and high <= 1
        and passes / n >= 0.95,
        "request_mae_pp": mean(r["abs_request_pp"] for r in rows),
        "batch_mae_pp": mean(r["batch_mae_pp"] for r in rows),
        "mismatches": sum(r["mismatches"] for r in rows),
    }


def variation(rows, by_wave=False):
    grouped = defaultdict(list)
    keys = ["load", "policy", "cap"] + (["wave"] if by_wave else [])
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    result = []
    for k, items in sorted(grouped.items()):
        items.sort(key=lambda r: r["round"])
        if (
            tuple(r["round"] for r in items) != ROUNDS
            or len({r["total"] for r in items}) != 1
        ):
            raise ValueError(("unmatched repeats", k))
        x = dict(zip(keys, k, strict=True))
        for engine in ["gpu", "sim"]:
            values = [r[engine + "_pct"] for r in items]
            for j, v in enumerate(values, 1):
                x[f"{engine}_r{j}"] = v
            x[engine + "_range_pp"] = max(values) - min(values)
            x[engine + "_sd_pp"] = stdev(values)
            x[engine + "_pair_pp"] = mean(
                abs(u - v) for u, v in combinations(values, 2)
            )
            x[engine + "_fixed_floor_pp"] = mean(
                abs(v - median(values)) for v in values
            )
        x["paired_mae_pp"] = mean(r["error_pp"] for r in items)
        x["worst_pp"] = max(r["error_pp"] for r in items)
        x["rounds_passed"] = sum(r["error_pp"] <= 1 for r in items)
        x["bias_pp"] = mean(r["sim_pct"] - r["gpu_pct"] for r in items)
        result.append(x)
    return result


def noise(rows):
    return {
        "n": len(rows),
        "variable_gpu": sum(r["gpu_range_pp"] > 0 for r in rows),
        "avg_gpu_pair_pp": mean(r["gpu_pair_pp"] for r in rows),
        "avg_gpu_range_pp": mean(r["gpu_range_pp"] for r in rows),
        "avg_gpu_sd_pp": mean(r["gpu_sd_pp"] for r in rows),
        "avg_gpu_fixed_floor_pp": mean(r["gpu_fixed_floor_pp"] for r in rows),
        "max_gpu_range_pp": max(r["gpu_range_pp"] for r in rows),
        "avg_sim_pair_pp": mean(r["sim_pair_pp"] for r in rows),
        "passing_all_rounds": sum(r["rounds_passed"] == 3 for r in rows),
    }


def summarize(cells, waves):
    if sorted((r["round"], r["load"], r["policy"], r["cap"]) for r in cells) != sorted(
        schedule()
    ):
        raise ValueError("missing or duplicate cell")
    combos = variation(cells)
    batches = variation(waves, True)
    rounds = {str(i): summary([r for r in cells if r["round"] == i]) for i in ROUNDS}
    strata = {
        f"r{i}-{tag}": summary(
            [r for r in cells if r["round"] == i and r["load"] == tag]
        )
        for i, tag in product(ROUNDS, TAGS)
    }
    info = {
        "overall": summary(cells),
        "by_round": rounds,
        "by_load_round": strata,
        "by_load": {t: summary([r for r in cells if r["load"] == t]) for t in TAGS},
        "round_success": sum(r["all_goals"] for r in rounds.values()),
        "load_round_success": sum(r["all_goals"] for r in strata.values()),
        "gpu_variation": noise(combos),
        "wave_variation": noise(batches),
        "variation_by_load": {
            tag: noise([r for r in combos if r["load"] == tag]) for tag in TAGS
        },
        "requests_per_engine": sum(r["requests"] for r in cells),
        "inputs_per_engine": sum(r["total"] for r in cells),
    }
    return info, combos, batches


def check_plan(root):
    for name in ("inputs", "analysis", "probability", "captures"):
        verify(root / f"{name}.sha256")
    proto = load(root / "protocol.json")
    baseline = Path(proto["baseline"])
    for name in ("inputs", "analysis"):
        verify(baseline / f"{name}.sha256")
    if (
        list(map(tuple, proto["schedule"])) != schedule()
        or proto["limits_pp"] != {"mean": 0.3, "policy": 0.5, "single": 1.0}
        or proto["pass_fraction"] != 0.95
    ):
        raise ValueError("protocol drift")
    if len((root / "captures.sha256").read_text().splitlines()) != 72:
        raise ValueError("all sealed captures required")
    for path, h in proto["prior_manifests"].items():
        if digest(path) != h:
            raise ValueError("historical manifest changed")
    seen = set(proto["excluded_prefixes"])
    for tag in TAGS:
        plans = [load(root / f"r{i}-{tag}" / "manifest.json") for i in ROUNDS]
        m = plans[0]
        roots = {w["key"][:8] for w in m["windows"]}
        if len(roots) != 12 or seen & roots or any(other != m for other in plans[1:]):
            raise ValueError("root overlap or non-identical repeats")
        if m["policies"] != POLICIES or m["capacities"] != CAPS or m["tag"] != tag:
            raise ValueError("bad grid")
        seen.update(roots)


def write_rows(path, rows, example):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=example)
        writer.writeheader()
        writer.writerows(rows)


def score(root):
    check_plan(root)
    cells, waves, requests, choices = [], [], [], []
    for i, tag in product(ROUNDS, TAGS):
        name = f"r{i}-{tag}"
        folder = root / name
        m = load(folder / "manifest.json")
        for p, c in product(POLICIES, CAPS):
            x, w, r, d = score_cell(folder, m, p, c)
            key = {"round": i, "load": tag}
            cells.append({**key, **x, "pass_1pp": x["error_pp"] <= 1})
            for target, records in [(waves, w), (requests, r), (choices, d)]:
                target.extend({**key, **row} for row in records)
        check = score_counts([v for v in waves if v["round"] == i and v["load"] == tag])
        if check["mean_pp"] != mean(
            v["error_pp"] for v in cells if v["round"] == i and v["load"] == tag
        ):
            raise ValueError("inconsistent wave scoring")
        print("audited", name, flush=True)
    info, combos, batches = summarize(cells, waves)
    files = {
        "cells": cells,
        "waves": waves,
        "requests": requests,
        "decisions": choices,
        "variation": combos,
        "wave-variation": batches,
    }
    for name, rows in files.items():
        csv_write(root / f"{name}.csv", rows)
    write_rows(
        root / "differences.csv", [r for r in requests if r["delta"]], requests[0]
    )
    save(root / "summary.json", info)
    names = [
        "summary.json",
        "differences.csv",
        "inputs.sha256",
        "analysis.sha256",
        "captures.sha256",
        *(f"{name}.csv" for name in files),
    ]
    (root / "results.sha256").write_text(
        "".join(f"{digest(root / name)}  {root / name}\n" for name in names)
    )
    print(json.dumps(info["overall"], indent=2))


if __name__ == "__main__":
    score(Path(sys.argv[1]))
