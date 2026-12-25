"""Offline score of every matched repeat plus uncancelled and order diagnostics."""

import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from blind_report import csv_write, variability
from blind_trial import CAPS
from complex_trial import audit, check_grid, verify
from fit4060 import load, save
from matrix_score import aggregate, cell
from matrix_trial import POLICIES
from stress import compare


def overlap(rows):
    same = branch = 0
    for a, b in combinations(rows, 2):
        if max(a["start"], b["start"]) >= min(a["end"], b["end"]):
            continue
        x, y = a["session"], b["session"]
        if x == y:
            same += 1
        elif "/" in x and "/" in y and x.rsplit("/", 1)[0] == y.rsplit("/", 1)[0]:
            branch += 1
    return same, branch


def read(folder, key, nodes, limit, policy):
    stats = load(folder / "audit.json")
    got = audit(folder, nodes, limit, key, policy)
    if got != {k: v for k, v in stats.items() if k != "seconds"}:
        raise ValueError("audit changed")
    cfg = load(folder / "settings.json")
    if cfg.pop("device") != ("cpu" if key == "sim" else "cuda"):
        raise ValueError("wrong device")
    res = load(folder / "result.json")
    rows = [r for r in res["timeline"] if "rid" in r]
    same, branch = overlap(rows)
    extra = {
        "peak": res["peak"],
        "batch": stats["max_batch"],
        "same_pairs": same,
        "sibling_pairs": branch,
        "evicted": res["evicted"],
        "choices": stats["choices"],
        "overrides": stats["overrides_lru"],
        "elapsed": res["elapsed"],
        "wall": stats["seconds"],
    }
    for name in ["arrival", "first_step"]:
        rank = {k: i for i, k in enumerate(stats[name])}
        for r in rows:
            r[name] = rank[r["id"]]
    return (
        cfg,
        {"rows": rows, "evicted": res["evicted"]},
        {key + "_" + k: v for k, v in extra.items()},
    )


def paired(rep, p, c, sim, gpu):
    match = compare(sim, gpu)
    score = cell(p, c, [match])
    diffs = []
    for s, g in zip(sim["rows"], gpu["rows"], strict=True):
        if s["id"] != g["id"]:
            raise ValueError("unpaired IDs")
        diffs.append(
            {
                "rep": rep,
                "policy": p,
                "cap": c,
                "id": s["id"],
                "session": s["session"],
                "turn": s["turn"],
                "prompt": s["prompt"],
                "sim_hits": s["hits"],
                "gpu_hits": g["hits"],
                "delta": s["hits"] - g["hits"],
                "sim_start": s["start"],
                "gpu_start": g["start"],
                "sim_arrival": s["arrival"],
                "gpu_arrival": g["arrival"],
                "sim_step_rank": s["first_step"],
                "gpu_step_rank": g["first_step"],
            }
        )
    score.update(
        rep=rep,
        requests=len(diffs),
        mismatches=len(match["differences"]),
        uncancelled_pp=match["weighted_request_error_pp"],
        arrival_rank_changes=sum(x["sim_arrival"] != x["gpu_arrival"] for x in diffs),
        step_rank_changes=sum(x["sim_step_rank"] != x["gpu_step_rank"] for x in diffs),
    )
    return score, diffs


def summarize(rows):
    rounds = [aggregate([x for x in rows if x["rep"] == rep]) for rep in (1, 2, 3)]
    if len(rows) != 36:
        raise ValueError("expected 36 pairs")
    grid = []
    for p, c in product(POLICIES, CAPS):
        group = [x for x in rows if x["policy"] == p and x["cap"] == c]
        a = [x["sim_pct"] for x in group]
        b = [x["gpu_pct"] for x in group]
        v = variability(b, a)
        grid.append(
            {
                "policy": p,
                "cap": c,
                "sim_pct": mean(a),
                "gpu_pct": mean(b),
                "mean_pp": v["paired"],
                "max_pp": max(x["error_pp"] for x in group),
                "gpu_pair_pp": v["gpu_pair"],
                "sim_pair_pp": v["sim_pair"],
                "gpu_range_pp": v["spread"],
                "sim_range_pp": max(a) - min(a),
                "fixed_first_pp": v["fixed_first"],
                "all_pairs_pp": mean(abs(i - j) for i, j in product(a, b)),
                "uncancelled_pp": mean(x["uncancelled_pp"] for x in group),
                "gpu_median_mad_pp": v["floor"],
            }
        )
    report = {
        "grid": grid,
        "rounds": rounds,
        "mean_pp": mean(x["error_pp"] for x in rows),
        "worst": max(rows, key=lambda x: x["error_pp"]),
        "per_policy": {
            p: mean(x["error_pp"] for x in rows if x["policy"] == p) for p in POLICIES
        },
        "per_cap": {
            c: mean(x["error_pp"] for x in rows if x["cap"] == c) for c in CAPS
        },
        "within_08": sum(x["error_pp"] <= 0.8 for x in rows),
        "within_1": sum(x["error_pp"] <= 1 for x in rows),
        "mismatches": sum(x["mismatches"] for x in rows),
        "requests": sum(x["requests"] for x in rows),
    }
    for field in (
        "gpu_pair_pp",
        "sim_pair_pp",
        "gpu_range_pp",
        "sim_range_pp",
        "fixed_first_pp",
        "all_pairs_pp",
        "uncancelled_pp",
        "gpu_median_mad_pp",
    ):
        report[field] = mean(x[field] for x in grid)
    return report


def score(root):
    verify(root)
    for key in ("sim", "gpu"):
        check_grid(root, key)
    m = load(root / "protocol.json")
    nodes = load(root / "nodes.json")
    rows = []
    requests = []
    for rep, p, c in m["schedule"]:
        a, b = [
            read(root / key / str(rep) / p / str(c), key, nodes, m["limit"], p)
            for key in ("sim", "gpu")
        ]
        if a[0] != b[0]:
            raise ValueError("settings drift")
        row, detail = paired(rep, p, c, a[1], b[1])
        rows.append({**row, **a[2], **b[2]})
        requests += detail
    report = summarize(rows)
    for key in ("sim", "gpu"):
        report[key] = {}
        for stat in (
            "peak",
            "batch",
            "same_pairs",
            "sibling_pairs",
            "evicted",
            "elapsed",
            "wall",
            "choices",
            "overrides",
        ):
            vals = [r[f"{key}_{stat}"] for r in rows]
            report[key][stat] = [min(vals), mean(vals), max(vals), sum(vals)]
    for field in ("arrival_rank_changes", "step_rank_changes"):
        report[field] = sum(r[field] for r in rows)
    rqs = [n for n in nodes if not n.get("gate")]
    report["load"] = {
        "original_in": sum(n["original_in"] for n in rqs),
        "original_out": sum(n["original_out"] for n in rqs),
        "input": sum(len(n["input_ids"]) for n in rqs),
        "output": sum(n["output"] for n in rqs),
        "peak_prompt": max(len(n["input_ids"]) for n in rqs),
        "sessions": dict(Counter(n["session"] for n in rqs)),
    }
    cost = Counter()
    for r in requests:
        cost[r["id"]] += abs(r["delta"])
    report["top_losses"] = cost.most_common(10)
    report["absolute_tokens"] = sum(cost.values())
    csv_write(root / "pairs.csv", rows)
    csv_write(root / "grid.csv", report["grid"])
    csv_write(root / "requests.csv", requests)
    save(root / "summary.json", report)
    print("mean / worst pp", report["mean_pp"], report["worst"]["error_pp"])


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
