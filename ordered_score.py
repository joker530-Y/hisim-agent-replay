"""Sealed ten-repeat evaluation. Separate within-GPU variance from mean bias."""

import sys
from collections import defaultdict
from itertools import combinations
from math import sqrt
from pathlib import Path
from statistics import mean, median, pvariance

from blind_report import csv_write
from complex_score import read
from fit4060 import load, save
from ordered_trial import validate_grid, verify_files, workdir


def split(pred, values):
    if len(values) < 2:
        raise ValueError("missing repeats")
    bias = pred - mean(values)
    variance = pvariance(values)
    mse = mean((pred - y) ** 2 for y in values)
    if abs(mse - variance - bias * bias) > 1e-8:
        raise ValueError("invalid decomposition")
    return {
        "bias": bias,
        "variance": variance,
        "mse": mse,
        "pair": mean(abs(a - b) for a, b in combinations(values, 2)),
        "fixed_floor": mean(abs(y - median(values)) for y in values),
        "range": max(values) - min(values),
    }


def interval_score(low, high, y):
    if not low <= high:
        raise ValueError("inverted interval")
    return high - low + 20 * max(low - y, y - high, 0)


def crps(samples, actual):
    if not samples:
        raise ValueError("empty forecast")
    return mean(abs(x - actual) for x in samples) - 0.5 * mean(
        abs(a - b) for a in samples for b in samples
    )


def compare(x, rows):
    if x["inputs"] != {k: [r["digest"], r["prompt"]] for k, r in rows.items()}:
        raise ValueError("pairing")
    total = x["n"]
    pp = 100 / total
    y = sum(r["hits"] for r in rows.values())
    lo, hi = x["interval"]
    ans = {
        "gpu_pct": y * pp,
        "sim_pct": x["point"] * pp,
        "error": abs(x["point"] - y) * pp,
        "covered": int(lo <= y <= hi),
        "width": (hi - lo) * pp,
        "winkler": interval_score(lo, hi, y) * pp,
        "raw_cover": int(x["lo"] <= y <= x["hi"]),
        "raw_width": (x["hi"] - x["lo"]) * pp,
        "crps": crps(x["scenarios"], y) * pp,
        "raw_crps": crps(x["raw"], y) * pp,
        "requests": len(rows),
        "request_cover": mean(
            x["mass"][k]["lo"] <= r["hits"] <= x["mass"][k]["hi"]
            for k, r in rows.items()
        ),
        "actual_partial": sum(
            0 < r["hits"] < x["mass"][k]["depth"] for k, r in rows.items()
        ),
    }
    for name, value in x["totals"].items():
        ans["mae_" + name] = abs(value - y) * pp
    for name in ["binary", "partial", "adjusted"]:
        ans["req_" + name] = (
            sum(abs(x[name][k] - r["hits"]) for k, r in rows.items()) * pp
        )
    return ans


def aggregate(rows, cells):
    if len(rows) != 90 or len(cells) != 9:
        raise ValueError("incomplete mode")
    means = {
        k: mean(r[k] for r in rows)
        for k in rows[0]
        if k not in ["mode", "tag", "policy", "cap", "rep"]
    }
    means.update(
        worst=max(r["error"] for r in rows),
        passed=sum(r["covered"] for r in rows),
        within_rmse=sqrt(mean(r["variance"] for r in cells)),
        bias_rmse=sqrt(mean(r["bias"] ** 2 for r in cells)),
        rmse=sqrt(mean(r["mse"] for r in cells)),
        between_gpu=mean(r["pair"] for r in cells),
        mean_abs_bias=mean(abs(r["bias"]) for r in cells),
        floor=mean(r["fixed_floor"] for r in cells),
        cpu_spread=mean(r["cpu_range"] for r in cells),
        met=means["error"] <= 0.05 and means["covered"] >= 0.9,
    )
    return means


def score(root):
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "forecast.seal"))
    for key in ("sim", "gpu"):
        validate_grid(root, key)
    m = load(root / "protocol.json")
    pred = load(root / "predictions.json")
    cells = []
    allrows = []
    stats = {}
    requests = []
    for mode, n in m["gpu"].items():
        if n != 10:
            raise ValueError("expected ten repeats")
        for t, p, c in m["cases"]:
            x = pred[f"{mode}-{t}-{p}-{c}"]
            nodes = load(root / (t + ".json"))
            expected = [k for group in m["waves"][t] for k in group if k in x["inputs"]]
            ident = {"mode": mode, "tag": t, "policy": p, "cap": c}
            cfg = None
            rows = []
            traces = defaultdict(set)
            for key, size in [("sim", m["cpu"][mode]), ("gpu", n)]:
                for i in range(1, size + 1):
                    path = workdir(root, key, mode, i, t, p, c)
                    setting, res, extra = read(path, key, nodes, m["limit"], p)
                    if cfg is None:
                        cfg = setting
                    if setting != cfg or setting["max_total_num_tokens"] != c:
                        raise ValueError("settings drift")
                    audit = load(path / "audit.json")
                    if mode == "fixed" and audit["arrival"] != expected:
                        raise ValueError("unexpected order")
                    for field in ("arrival", "first_step"):
                        traces[field].add(tuple(audit[field]))
                    by = {r["id"]: r for r in res["rows"]}
                    if x["inputs"] != {
                        k: [r["digest"], r["prompt"]] for k, r in by.items()
                    }:
                        raise ValueError("input drift")
                    if key == "sim":
                        continue
                    row = {
                        **ident,
                        "rep": i,
                        **compare(x, by),
                        "elapsed": extra["gpu_elapsed"],
                        "evicted": extra["gpu_evicted"],
                        "batch": extra["gpu_batch"],
                    }
                    for k, r in by.items():
                        v = x["mass"][k]
                        requests.append(
                            {
                                **ident,
                                "rep": i,
                                "id": k,
                                "depth": v["depth"],
                                "binary": x["binary"][k],
                                "partial": x["partial"][k],
                                "adjusted": x["adjusted"][k],
                                "gpu": r["hits"],
                                "partial_p": v["partial"],
                                "lo": v["lo"],
                                "hi": v["hi"],
                            }
                        )
                    rows.append(row)
            allrows.extend(rows)
            pp = 100 / x["n"]
            vals = [r["gpu_pct"] for r in rows]
            cells.append(
                {
                    **ident,
                    "mae": mean(r["error"] for r in rows),
                    "worst": max(r["error"] for r in rows),
                    "coverage": sum(r["covered"] for r in rows),
                    "width": rows[0]["width"],
                    "pred": pp * x["point"],
                    "gpu": mean(vals),
                    "cpu_range": (max(x["raw"]) - min(x["raw"])) * pp,
                    **split(x["point"] * pp, vals),
                    "orders": len(traces["arrival"]),
                    "step_orders": len(traces["first_step"]),
                }
            )
        stats[mode] = aggregate(
            [r for r in allrows if r["mode"] == mode],
            [r for r in cells if r["mode"] == mode],
        )
        print(mode, stats[mode], flush=True)
    csv_write(root / "pairs.csv", allrows)
    csv_write(root / "cells.csv", cells)
    csv_write(root / "requests.csv", requests)
    save(root / "summary.json", stats)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
