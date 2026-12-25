"""Only offline scoring reads GPU responses. Metrics are percentage points."""

import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from complex_trial import check_grid, verify
from fit4060 import load, save
from visibility_predict import frozen, grid, verify_predictions


def labels(folder):
    verify(folder)
    check_grid(folder, "gpu")
    data = {}
    for p, c in grid():
        trials = []
        for i in (1, 2, 3):
            result = load(folder / "gpu" / str(i) / p / str(c) / "result.json")
            trials.append({r["id"]: r for r in result["timeline"] if "rid" in r})
        data[f"{p}-{c}"] = trials
    return data


def measure(hits, target):
    if set(hits) != set(target) or not hits:
        raise ValueError("request set")
    n = sum(r["prompt"] for r in target.values())
    if any(
        type(v) is not int or v < 0 or v >= target[k]["prompt"] for k, v in hits.items()
    ):
        raise ValueError("hit bounds")
    diff = [v - target[k]["hits"] for k, v in hits.items()]
    return {
        "total": n,
        "requests": len(diff),
        "sim_hits": sum(hits.values()),
        "gpu_hits": sum(r["hits"] for r in target.values()),
        "abs_tokens": sum(map(abs, diff)),
        "mismatches": sum(x != 0 for x in diff),
        "signed": 100 * sum(diff) / n,
        "error": 100 * abs(sum(diff)) / n,
        "uncancelled": 100 * sum(map(abs, diff)) / n,
    }


def report(rows):
    if not rows:
        raise ValueError("no paired trials")
    out = {
        "groups": len(rows),
        "mean": mean(r["error"] for r in rows),
        "worst": max(r["error"] for r in rows),
        "request": mean(r["uncancelled"] for r in rows),
        "pooled_request": 100
        * sum(r["abs_tokens"] for r in rows)
        / sum(r["total"] for r in rows),
        "pass05": sum(r["error"] <= 0.5 for r in rows),
        "pass08": sum(r["error"] <= 0.8 for r in rows),
        "joint_pass": sum(r["error"] <= 0.5 and r["uncancelled"] <= 0.3 for r in rows),
        "mismatches": sum(r["mismatches"] for r in rows),
        "requests": sum(r["requests"] for r in rows),
    }
    out["pass_rate"] = 100 * out["pass05"] / len(rows)
    out["met"] = (
        out["mean"] <= 0.05
        and out["worst"] <= 0.5
        and out["request"] <= 0.3
        and out["pass_rate"] >= 98
    )
    return out


def floor(trials):
    if len(trials) != 3:
        raise ValueError("need three repeats")
    n = sum(r["prompt"] for r in trials[0].values())
    units = 100 / n
    totals = [sum(r["hits"] for r in t.values()) for t in trials]
    med = {k: median(t[k]["hits"] for t in trials) for k in trials[0]}
    return {
        "total_min": units * mean(abs(v - median(totals)) for v in totals),
        "request_min": mean(measure(med, t)["uncancelled"] for t in trials),
        "pair_total": units * mean(abs(x - y) for x, y in combinations(totals, 2)),
        "pair_request": mean(
            measure({k: r["hits"] for k, r in a.items()}, b)["uncancelled"]
            for a, b in combinations(trials, 2)
        ),
        "range": units * (max(totals) - min(totals)),
    }


def evaluate(tag, pred, truth):
    records = defaultdict(list)
    limits = []
    recovery = []
    detail = []
    for p, c in grid():
        key = f"{p}-{c}"
        x = pred[key]
        limits.append({"tag": tag, "policy": p, "cap": c, **floor(truth[key])})
        for rep, t in enumerate(truth[key], 1):
            ident = {"tag": tag, "policy": p, "cap": c, "rep": rep}
            if x["inputs"] != {k: [r["digest"], r["prompt"]] for k, r in t.items()}:
                raise ValueError("input mismatch")
            for name, h in x["plans"].items():
                records[name].append({**ident, **measure(h, t)})
            for k, v in x["recovery"].items():
                if v["probability"] is None:
                    continue
                alive = int(t[k]["hits"] >= v["prefix"])
                recovery.append(
                    {
                        **ident,
                        "id": k,
                        **v,
                        "gpu_start": t[k]["start"],
                        "alive": alive,
                        "brier": (v["probability"] - alive) ** 2,
                        "absolute_time_s": abs(v["start"] - t[k]["start"]),
                    }
                )
            for k, v in t.items():
                detail.append(
                    {
                        **ident,
                        "id": k,
                        "prompt": v["prompt"],
                        "gpu": v["hits"],
                        "prediction": x["plans"]["full"][k],
                        "delta": x["plans"]["full"][k] - v["hits"],
                        "arrival": v["start"],
                    }
                )
    return records, limits, recovery, detail


def grouped(rows, key):
    return {
        str(k): report([r for r in rows if r[key] == k])
        for k in sorted({r[key] for r in rows})
    }


def score(root):
    verify_predictions(root)
    records = defaultdict(list)
    limits = []
    recovery = []
    detail = []
    totals = {}
    for tag in frozen(root)["blind"]:
        folder = root / tag
        pred = load(folder / "predictions.json")
        data = labels(folder)
        for p, c in grid():
            for rep in range(1, 4):
                path = Path(str(rep)) / p / str(c)
                a, b = [
                    load(folder / key / path / "settings.json")
                    for key in ("sim", "gpu")
                ]
                if a.pop("device") != "cpu" or b.pop("device") != "cuda" or a != b:
                    raise ValueError("server drift")
        rs, ls, rc, d = evaluate(tag, pred, data)
        for name, rows in rs.items():
            records[name].extend(rows)
        limits.extend(ls)
        recovery.extend(rc)
        detail.extend(d)
        totals[tag] = {name: report(rows) for name, rows in rs.items()}
    rows = records["full"]
    if (
        len(rows) != 72
        or len({(r["tag"], r["policy"], r["cap"], r["rep"]) for r in rows}) != 72
    ):
        raise ValueError("incomplete matrix")
    summary = {
        "by_model": {name: report(x) for name, x in records.items()},
        "by_load": totals,
        "by_policy": grouped(rows, "policy"),
        "by_capacity": grouped(rows, "cap"),
        "by_round": grouped(rows, "rep"),
        "worst": max(rows, key=lambda r: r["error"]),
        "stability": {
            k: mean(r[k] for r in limits)
            for k in ("total_min", "request_min", "pair_total", "pair_request", "range")
        },
        "recovery": {
            "n": len(recovery),
            "eta_mae_s": mean(r["absolute_time_s"] for r in recovery),
            "brier": mean(r["brier"] for r in recovery),
            "accuracy": mean((r["probability"] >= 0.5) == r["alive"] for r in recovery),
            "alive": mean(r["alive"] for r in recovery),
        },
    }
    csv_write(
        root / "ablation.csv",
        [{"method": name, **report(x)} for name, x in records.items()],
    )
    csv_write(root / "pairs.csv", rows)
    csv_write(
        root / "variants.csv",
        [{"method": name, **r} for name, x in records.items() for r in x],
    )
    csv_write(root / "limits.csv", limits)
    csv_write(root / "recovery.csv", recovery)
    csv_write(root / "requests.csv", detail)
    save(root / "summary.json", summary)
    print(summary["by_model"]["full"], summary["stability"])


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
