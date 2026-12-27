"""Evaluate all frozen seed quartets against the same ten natural GPU captures."""

import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from fit4060 import load, save
from joint_model import LOSS, graph, trace
from joint_score import floor_pp
from ordered_trial import validate_grid, verify_files, workdir
from prop_events import decorate
from prop_predict import MODES, evaluate
from tail_score import metrics, summarize


def aggregate(rows):
    out = summarize(rows)
    out["floor"] = mean(x["floor"] for x in rows)
    out["excess"] = out["mae"] - out["floor"]
    out["worst_policy"] = max(
        mean(x["error"] - x["floor"] for x in rows if x["policy"] == p)
        for p in {x["policy"] for x in rows}
    )
    out["samples"] = mean(r["samples"] for r in rows)
    out["passed"] = int(
        out["excess"] <= 0.15
        and out["worst_policy"] <= 0.3
        and out["coverage"] >= 0.95
        and out["samples"] <= 4
    )
    return out


def probability(forecast, rows, gpu):
    # Large disagreement between GPU loss and the median CPU loss.
    # One binary target per comparable request per GPU repeat.
    stats = defaultdict(float)
    count = 0
    for k in rows[0]["states"]:
        center = median(t["states"][k]["loss"] for t in rows)
        y = sum(abs(row["states"][k]["loss"] - center) >= LOSS for row in gpu)
        count += len(gpu)
        stats["changes"] += y
        for mode, probs in forecast["prob"].items():
            q = probs[k]
            if not 0 <= q <= 1:
                raise ValueError("invalid probability")
            stats[mode] += y * (1 - q) ** 2 + (len(gpu) - y) * q * q
    return {
        "count": count,
        "changes": int(stats["changes"]),
        **{m: stats[m] / count for m in forecast["prob"]},
    }


def score(root):
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "forecast.seal"))
    for dev in ("sim", "gpu"):
        validate_grid(root, dev)
    m = load(root / "protocol.json")
    pred = load(root / "predictions.json")
    model = load(root / "model.json")
    data = defaultdict(list)
    estimates = []
    outcomes = []
    costs = []
    events = []
    for t in m["tags"]:
        links = graph(load(root / (t + ".json")))
        for tag, p, c in m["cases"]:
            if t != tag:
                continue
            ident = {"tag": t, "policy": p, "cap": c}
            cfg = None
            rows = {}
            gpu = []
            for dev, limit in [("sim", 8), ("gpu", 10)]:
                for i in range(1, limit + 1):
                    w = workdir(root, dev, "natural", i, t, p, c)
                    settings = load(w / "settings.json")
                    device = settings.pop("device")
                    if cfg is None:
                        cfg = settings
                    if settings != cfg or device != ("cpu" if dev == "sim" else "cuda"):
                        raise ValueError("configuration drift")
                    if dev == "sim":
                        r = decorate(w, links, p)
                        rows[i] = r
                        costs.append(
                            {
                                **ident,
                                "rep": i,
                                "seed": m["seeds"][i - 1],
                                "seconds": r["time"],
                                "wall": r["wall"],
                            }
                        )
                    else:
                        r = trace(w, links, c, "cuda")
                        gpu.append(r)
                        outcomes.append(
                            {**ident, "rep": i, "actual": r["total"], "n": r["n"]}
                        )
                    if r["inputs"] != rows[1]["inputs"] or r["n"] != rows[1]["n"]:
                        raise ValueError("inputs mismatch")
            n = rows[1]["n"]
            floor = floor_pp([x["total"] for x in gpu], n)
            for group in combinations(rows, 4):
                code = "".join(map(str, group))
                x = pred[t + "-" + p][code]
                chosen = [rows[i] for i in group]
                test = evaluate(chosen, p, model, False)
                if (
                    test
                    != {
                        "methods": {"full": x["methods"]["full"]},
                        "seconds": x["seconds"],
                        "wall": x["wall"],
                        "n": x["n"],
                    }
                    or n != x["n"]
                ):
                    raise ValueError("subset leak")
                events.append({**ident, "seeds": code, **probability(x, chosen, gpu)})
                for method in MODES:
                    triple = x["methods"][method]
                    estimates.append(
                        {
                            **ident,
                            "seeds": code,
                            "method": method,
                            "point": triple[0],
                            "lo": triple[1],
                            "hi": triple[2],
                        }
                    )
                    data[method, code].extend(
                        {
                            **ident,
                            "floor": floor,
                            "samples": len(group),
                            **metrics(triple, v["total"], n),
                        }
                        for v in gpu
                    )
    groups = []
    result = {}
    for (method, code), rows in data.items():
        groups.append({"method": method, "seeds": code, **aggregate(rows)})
    for mode in MODES:
        result[mode] = {}
        for name in ("all", "1234"):
            rows = [
                x
                for (method, code), u in data.items()
                if method == mode and name in ("all", code)
                for x in u
            ]
            a = aggregate(rows)
            a.pop("passed")
            a["passes"] = sum(
                r["passed"]
                for r in groups
                if r["method"] == mode and name in ("all", r["seeds"])
            )
            for field in ("policy", "tag"):
                a[field] = {
                    k: aggregate([x for x in rows if x[field] == k])
                    for k in sorted({x[field] for x in rows})
                }
            result[mode][name] = a
    for k, records in [
        ("groups", groups),
        ("estimates", estimates),
        ("observations", outcomes),
        ("costs", costs),
        ("events", events),
    ]:
        csv_write(root / f"prop-{k}.csv", records)
    save(root / "summary.json", result)
    print(
        {k: v for k, v in result["full"]["all"].items() if k not in ("policy", "tag")}
    )


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
