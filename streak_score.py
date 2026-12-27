"""Compare locked CPU predictions to natural repeats. No fitting on the test set."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from fit4060 import load, save
from joint_model import LOSS, graph, trace
from joint_score import floor_pp, summary
from ordered_trial import validate_grid, verify_files, workdir
from streak_model import ages, bucket
from streak_predict import methods
from streak_trace import align, divergence
from tail_score import metrics


def diagnostics(pred, rows, target, observed, groups):
    ages_gpu = ages(target)
    for k, r in target["states"].items():
        j = r["prev"]
        missed = r["drop"]
        last = ages_gpu.get(j, 0)
        x = pred["events"][k]
        freq = mean(s["states"][k]["drop"] for s in rows)
        avg = mean(s["states"][k]["loss"] for s in rows)
        cut = int(observed[k]["loss"] >= LOSS)
        record = {
            "drop": missed,
            "frequency": freq,
            "prob": x["drop"],
            "freq_brier": (freq - missed) ** 2,
            "brier": (x["drop"] - missed) ** 2,
            "empirical_mae": abs(avg - r["loss"]),
            "loss_mae": abs(x["loss"] - r["loss"]),
            "cut": cut,
            "both": cut * missed,
        }
        if last:
            # Given the previous turn dropped, how likely is recovery now?
            prob = x["recovery"] / pred["events"][j]["drop"]
            if not 0 <= prob <= 1 + 1e-9:
                raise ValueError("invalid recovery probability")
            rec = [1 - s["states"][k]["drop"] for s in rows if s["states"][j]["drop"]]
            empirical = mean(rec) if rec else 1 - freq
            record.update(
                recover=1 - missed,
                p_recover=prob,
                recover_brier=(prob - (1 - missed)) ** 2,
                base_brier=(empirical - (1 - missed)) ** 2,
            )
        groups[bucket(last)].append(record)


def score(root):
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "forecast.seal"))
    for dev in ("sim", "gpu"):
        validate_grid(root, dev)
    pred = load(root / "predictions.json")
    m = load(root / "protocol.json")
    model = load(root / "model.json")
    pairs = []
    cells = []
    events = []
    gaps = []
    for tag in m["tags"]:
        nodes = load(root / (tag + ".json"))
        links = graph(nodes)
        for t, p, c in m["cases"]:
            if t != tag:
                continue
            ident = {"tag": t, "policy": p, "cap": c}
            o = pred[f"{t}-{p}"]
            n = o["n"]
            ref = o["reference"]
            selected = o["methods"]["risk"]["samples"]
            groups = defaultdict(list)
            cfg = None
            actual = []
            rows = []
            for dev, size in [("sim", 5), ("gpu", 10)]:
                for rep in range(1, size + 1):
                    w = workdir(root, dev, "natural", rep, t, p, c)
                    settings = load(w / "settings.json")
                    device = settings.pop("device")
                    if cfg is None:
                        cfg = settings
                    if cfg != settings or device != ("cpu" if dev == "sim" else "cuda"):
                        raise ValueError("settings mismatch")
                    r = trace(w, links, c, device)
                    if r["n"] != n or r["inputs"] != o["inputs"]:
                        raise ValueError("inputs mismatch")
                    if dev == "sim":
                        rows.append(r)
                        if rep == ref:
                            a = align(w, dev, nodes)
                        if rep == selected:
                            trial = methods(rows, p, model, False)
                            if trial != {
                                **o,
                                "methods": {"risk": o["methods"]["risk"]},
                            }:
                                raise ValueError("prefix-only mismatch")
                        continue
                    b = align(w, dev, nodes)
                    actual.append(r["total"])
                    diag = divergence(a, b, links)
                    if diag["delta"] != r["total"] - rows[ref - 1]["total"]:
                        raise ValueError("sum mismatch")
                    gaps.append(
                        {
                            **ident,
                            "rep": rep,
                            "reference": ref,
                            "ref_hits": rows[ref - 1]["total"],
                            **diag,
                        }
                    )
                    diagnostics(o, rows[:selected], r, b["observed"], groups)
            floor = floor_pp(actual, n)
            for name, rec in o["methods"].items():
                data = [
                    {
                        **ident,
                        "rep": i,
                        "method": name,
                        "floor": floor,
                        "samples": rec["samples"],
                        "seconds": rec["seconds"],
                        "wall": rec["wall"],
                        **metrics(rec["interval"], v, n),
                    }
                    for i, v in enumerate(actual, 1)
                ]
                pairs.extend(data)
                cells.append({**ident, "method": name, **summary(data)})
            for age, values in sorted(groups.items()):
                fields = [
                    "drop",
                    "frequency",
                    "prob",
                    "freq_brier",
                    "brier",
                    "empirical_mae",
                    "loss_mae",
                    "cut",
                    "both",
                    "recover",
                    "p_recover",
                    "recover_brier",
                    "base_brier",
                ]
                events.append(
                    {
                        **ident,
                        "age": age,
                        "count": len(values),
                        **{
                            k: mean(x[k] for x in values) if k in values[0] else ""
                            for k in fields
                        },
                    }
                )
    for key, data in [
        ("pairs", pairs),
        ("cells", cells),
        ("events", events),
        ("trace", gaps),
    ]:
        csv_write(root / f"streak-{key}.csv", data)
    results = {}
    for field in ["method", "tag", "policy"]:
        data = [r for r in pairs if field == "method" or r["method"] == "risk"]
        results[field] = {
            k: summary([r for r in data if r[field] == k])
            for k in sorted({r[field] for r in data})
        }
    save(root / "summary.json", results)
    print(results["method"]["risk"])


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
