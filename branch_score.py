"""Score sealed CPU-only forecasts against independent repetitions."""

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from blind_trial import digest
from branch_blind import schedule
from branch_capture import audit, checked
from branch_model import ARMS as CORE_ARMS
from branch_model import distance, history, order_key
from branch_predict import key
from fit4060 import load, save
from matrix_score import verify

ARMS = (*CORE_ARMS, "refined")


def stats(rows):
    avg = mean(r["error_pp"] for r in rows)
    worst = max(r["error_pp"] for r in rows)
    success = sum(r["error_pp"] <= 0.8 for r in rows)
    per = {
        p: mean(r["error_pp"] for r in rows if r["policy"] == p)
        for p in sorted({r["policy"] for r in rows})
    }
    return {
        "n": len(rows),
        "mean_pp": avg,
        "worst_pp": worst,
        "per_policy": per,
        "success": success,
        "rate": success / len(rows),
        "within_005": sum(r["error_pp"] <= 0.05 for r in rows),
        "all_goals": avg <= 0.05
        and max(per.values()) <= 0.15
        and worst <= 0.8
        and success / len(rows) >= 0.98,
        "request_abs_pp": mean(r["request_abs_pp"] for r in rows),
        "bias_pp": mean(r["signed_pp"] for r in rows),
    }


def summarize(cells, stage):
    info = {a: stats([r for r in cells if r["arm"] == a]) for a in ARMS}
    arm = [r for r in cells if r["arm"] == "refined"]
    for k in ("tag", "round", "cap"):
        info[k] = {
            v: stats([r for r in arm if r[k] == v]) for v in sorted({r[k] for r in arm})
        }
    groups = defaultdict(list)
    for r in arm:
        groups[r["case"]].append(r)
    variation = []
    for case, rows in sorted(groups.items()):
        rows.sort(key=lambda x: x["round"])
        if [r["round"] for r in rows] != list(
            range(1, 11 if stage == "dev" else 4)
        ) or len({r["point_pct"] for r in rows}) != 1:
            raise ValueError("unmatched repeats")
        y = [r["actual_pct"] for r in rows]
        rec = {
            "case": case,
            "gpu_min": min(y),
            "gpu_max": max(y),
            "gpu_range_pp": max(y) - min(y),
            "gpu_pair_pp": mean(abs(a - b) for a, b in combinations(y, 2)),
            "fixed_floor_pp": mean(abs(v - median(y)) for v in y),
            "minimax_floor_pp": (max(y) - min(y)) / 2,
            "point_pct": rows[0]["point_pct"],
            "gpu_states": json.dumps(Counter(y)),
            "passes": sum(r["error_pp"] <= 0.8 for r in rows),
        }
        for a in ARMS:
            rec[a + "_pp"] = mean(
                r["error_pp"] for r in cells if r["case"] == case and r["arm"] == a
            )
        variation.append(rec)
    info["noise"] = {
        k: mean(v[k] for v in variation)
        for k in ("gpu_pair_pp", "gpu_range_pp", "fixed_floor_pp")
    }
    info["case_all_pass"] = sum(
        v["passes"] == (10 if stage == "dev" else 3) for v in variation
    )
    return info, variation


def score(root, stage):
    grid = root / stage
    verify(root / "base.sha256")
    verify(grid / "predictions.sha256")
    verify(grid / "final.sha256")
    if stage == "blind":
        verify(root / "freeze.sha256")
    hw = load(grid / "hardware.json")
    proto = load(grid / "protocol.json")
    order = list(map(tuple, proto["schedule"]))
    if (
        len(hw) != len(order)
        or len(set(order)) != len(order)
        or (stage == "blind" and order != schedule())
    ):
        raise ValueError("incomplete hardware schedule")
    predictions = load(grid / "final.json")
    cells, details, orders = [], [], []
    for rep, t, p, c in order:
        m = load(grid / t / "manifest.json")
        path = grid / "gpu" / str(rep) / t / p / str(c)
        if checked(path) != hw[str(path.relative_to(grid))]:
            raise ValueError("hardware record changed")
        events, batches, _ = audit(path, m, "gpu", p)
        truth = history(events, batches)
        ident = key(t, p, c)
        output = predictions[ident]
        traces = load(grid / "forecast" / f"{ident}.json")
        basekey = {"round": rep, "case": ident, "tag": t, "policy": p, "cap": c}
        local = []
        for j, (w, f) in enumerate(zip(truth, output, strict=True)):
            actual = order_key(w)
            orders.append(
                {
                    **basekey,
                    "wave": j + 1,
                    "chosen": f["order_branch"],
                    "base_distance": distance(order_key(traces["base"][j]), actual),
                    "predicted_distance": distance(
                        [tuple(x) for x in f["episodes"]], actual
                    ),
                }
            )
            for r, y in zip(w["rows"], f["rows"], strict=True):
                if any(r[k] != y[k] for k in ("session", "turn", "digest", "tag")):
                    raise ValueError("forecast pairing")
                local.append(
                    {
                        **basekey,
                        "wave": j + 1,
                        "session": r["session"],
                        "turn": r["turn"],
                        "mode": y["mode"],
                        "true_hits": r["hit"],
                        "gpu_cut": r["cut"],
                        "gpu_phase": r["arr_phase"],
                        "scenarios": json.dumps(y["hits"]),
                        "previous_cuts": json.dumps(y["entry_cuts"]),
                        **y["pred"],
                    }
                )
        details.extend(local)
        total = sum(w["input"] for w in truth)
        gpu = sum(r["true_hits"] for r in local)
        for a in ARMS:
            point = sum(r[a] for r in local)
            cells.append(
                {
                    **basekey,
                    "arm": a,
                    "input": total,
                    "gpu_hits": gpu,
                    "predicted_hits": point,
                    "actual_pct": 100 * gpu / total,
                    "point_pct": 100 * point / total,
                    "signed_pp": 100 * (point - gpu) / total,
                    "error_pp": 100 * abs(point - gpu) / total,
                    "request_abs_pp": 100
                    * sum(abs(r[a] - r["true_hits"]) for r in local)
                    / total,
                }
            )
    info, variation = summarize(cells, stage)
    info["requests"] = len(details)
    info["inputs"] = sum(r["input"] for r in cells if r["arm"] == "refined")
    info["decisions"] = dict(Counter(r["mode"] for r in details))
    info["order_audit"] = {
        k: mean(r[k] for r in orders) for k in ["base_distance", "predicted_distance"]
    }
    csv_write(grid / "arms.csv", cells)
    csv_write(grid / "cases.csv", variation)
    csv_write(grid / "orders.csv", orders)
    csv_write(grid / "requests.csv", details)
    csv_write(grid / "cells.csv", [r for r in cells if r["arm"] == "refined"])
    save(grid / "summary.json", info)
    names = [
        "arms.csv",
        "cases.csv",
        "orders.csv",
        "requests.csv",
        "cells.csv",
        "summary.json",
        "hardware.json",
        "final.sha256",
    ]
    files = [grid / n for n in names] + [Path("branch_score.py")]
    (grid / "results.sha256").write_text("".join(f"{digest(f)}  {f}\n" for f in files))
    print(json.dumps({a: info[a] for a in ARMS}, indent=2))


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve(), sys.argv[2])
