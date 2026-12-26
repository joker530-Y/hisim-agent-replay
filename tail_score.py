"""Held-out scoring only. Width, interval score, event losses, CPU baselines."""

import sys
from pathlib import Path
from statistics import mean, median, pvariance

from blind_report import csv_write
from fit4060 import load, save
from ordered_trial import validate_grid, verify_files, workdir
from tail_model import observe


def metrics(triple, hits, n):
    point, lo, hi = triple
    if not 0 <= lo <= point <= hi <= n or not 0 <= hits <= n:
        raise ValueError("invalid interval")
    miss = max(lo - hits, 0, hits - hi)
    return {
        "point": point,
        "lo": lo,
        "hi": hi,
        "actual": hits,
        "n": n,
        "error": 100 * abs(point - hits) / n,
        "covered": int(not miss),
        "width": 100 * (hi - lo) / n,
        "score": 100 * (hi - lo + 40 * miss) / n,
    }


def summarize(rows):
    if not rows:
        raise ValueError("empty")
    return {
        "count": len(rows),
        "mae": mean(r["error"] for r in rows),
        "worst": max(r["error"] for r in rows),
        "covered": sum(r["covered"] for r in rows),
        "coverage": mean(r["covered"] for r in rows),
        "width": mean(r["width"] for r in rows),
        "interval_score": mean(r["score"] for r in rows),
    }


def grouped(rows, field):
    return {
        str(k): summarize([r for r in rows if r[field] == k])
        for k in sorted({r[field] for r in rows})
    }


def score(root):
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "forecast.seal"))
    for device in ["sim", "gpu"]:
        validate_grid(root, device)
    m = load(root / "protocol.json")
    pred = load(root / "predictions.json")
    primary = load(root / "locked.json")["primary"]
    nodes = {t: load(root / (t + ".json")) for t in m["tags"]}
    pairs = []
    event = []
    cells = []
    for t, p, c in m["cases"]:
        key = f"{t}-{p}-{c}"
        o = pred[key]
        x, y = o["x"], o["y"]
        n = x["n"]
        vals = []
        ident = {"tag": t, "policy": p, "cap": c}
        config = None
        for device in ("sim", "gpu"):
            for i in range(1, m["cpu" if device == "sim" else "gpu"]["natural"] + 1):
                w = workdir(root, device, "natural", i, t, p, c)
                cfg = load(w / "settings.json")
                if cfg.pop("device") != ("cpu" if device == "sim" else "cuda"):
                    raise ValueError("device mismatch")
                if config is None:
                    config = cfg
                if config != cfg or cfg["max_total_num_tokens"] != c:
                    raise ValueError("settings drift")
                if device == "sim":
                    continue
                rows = observe(w, device, nodes[t])
                if x["inputs"] != {
                    k: [r["digest"], r["prompt"]] for k, r in rows.items()
                }:
                    raise ValueError("mismatch")
                total = sum(r["hits"] for r in rows.values())
                vals.append(total)
                evicted = load(w / "result.json")["evicted"]
                for method, triple in o["intervals"].items():
                    pairs.append(
                        {
                            **ident,
                            "rep": i,
                            "method": method,
                            "evicted": evicted,
                            **metrics(triple, total, n),
                        }
                    )
                for k, r in rows.items():
                    risk = x["risk"][k]
                    event.append(
                        {
                            **ident,
                            "rep": i,
                            "id": k,
                            "bucket": risk["bucket"],
                            "event": r["event"],
                            "loss": r["loss"],
                            "prob": y["prob"][k],
                            "empirical": risk["raw"],
                        }
                    )
        chosen = [
            r
            for r in pairs
            if r["method"] == primary and all(r[a] == b for a, b in ident.items())
        ]
        if len(chosen) != 10:
            raise ValueError("repeat count")
        cells.append(
            {
                **ident,
                **summarize(chosen),
                "floor": mean(abs(v - median(vals)) for v in vals) * 100 / n,
                "bias": abs(y["point"] - mean(vals)) * 100 / n,
                "variance": pvariance(vals) * (100 / n) ** 2,
                "raw_cpu_range": 100 * (max(x["totals"]) - min(x["totals"])) / n,
            }
        )
    selected = [r for r in pairs if r["method"] == primary]
    if len(selected) != 160 or len(cells) != 16:
        raise ValueError("missing trial")
    summary = {
        "methods": grouped(pairs, "method"),
        "groups": {
            field: grouped(selected, field) for field in ["tag", "policy", "cap", "rep"]
        },
        "floor": mean(r["floor"] for r in cells),
        "mean_bias": mean(r["bias"] for r in cells),
        "variance": mean(r["variance"] for r in cells),
    }
    bins = []
    for bucket in ["all", *sorted({r["bucket"] for r in event})]:
        sample = [r for r in event if bucket == "all" or r["bucket"] == bucket]
        bins.append(
            {
                "bucket": bucket,
                "n": len(sample),
                "observed": sum(r["event"] for r in sample),
                "rate": mean(r["event"] for r in sample),
                "predicted": mean(r["prob"] for r in sample),
                "raw": mean(r["empirical"] for r in sample),
                "brier": mean((r["event"] - r["prob"]) ** 2 for r in sample),
                "brier_raw": mean((r["event"] - r["empirical"]) ** 2 for r in sample),
            }
        )
    summary["events"] = bins[0]
    for name, data in [
        ("pairs", pairs),
        ("cells", cells),
        ("events", event),
        ("bins", bins),
    ]:
        csv_write(root / (name + ".csv"), data)
    save(root / "summary.json", summary)
    print(summary["methods"], summary["events"], flush=True)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
