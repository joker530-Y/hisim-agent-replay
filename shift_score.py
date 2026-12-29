"""Independent paired evaluation by tag, split, policy, seed quartet and ablation."""

import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from fit4060 import load, save
from joint_model import graph, trace
from joint_score import floor_pp
from ordered_trial import validate_grid, verify_files, workdir
from prop_events import decorate
from prop_score import aggregate
from shift_model import MODES, candidates
from shift_predict import select_model
from tail_score import metrics


def score(root):
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "forecast.seal"))
    for dev in ("sim", "gpu"):
        validate_grid(root, dev)
    m = load(root / "protocol.json")
    models = load(root / "model.json")
    estimates = []
    obs = []
    costs = []
    states = []
    labels = {}
    pred = load(root / "predictions.json")
    for t, roots in m["tags"].items():
        links = graph(load(root / (t + ".json")))
        model = select_model(models, t, roots)
        for tag, p, c in m["cases"]:
            if t != tag:
                continue
            ident = {"split": m["splits"][t], "tag": t, "policy": p, "cap": c}
            cfg = None
            actual = []
            rows = {}
            for dev, limit in [("sim", 8), ("gpu", 10)]:
                for i in range(1, limit + 1):
                    w = workdir(root, dev, "natural", i, t, p, c)
                    settings = load(w / "settings.json")
                    device = settings.pop("device")
                    if cfg is None:
                        cfg = settings
                    if cfg != settings or device != ("cpu" if dev == "sim" else "cuda"):
                        raise ValueError("configuration mismatch")
                    meta = load(w / "result.json")
                    extra = {"peak": meta["peak"], "evicted": meta["evicted"]}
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
                                **extra,
                            }
                        )
                    else:
                        r = trace(w, links, c, "cuda")
                        actual.append(r["total"])
                        obs.append(
                            {
                                **ident,
                                "rep": i,
                                "n": r["n"],
                                "actual": r["total"],
                                **extra,
                            }
                        )
                    if r["inputs"] != rows[1]["inputs"] or r["n"] != rows[1]["n"]:
                        raise ValueError("unpaired inputs")
            n = rows[1]["n"]
            labels[t, p] = actual, n, floor_pp(actual, n)
            for group in combinations(rows, 4):
                code = "".join(map(str, group))
                x = pred[t + "-" + p][code]
                isolated = candidates([rows[i] for i in group], p, model, False)
                if (
                    isolated != {**x, "methods": {"transfer": x["methods"]["transfer"]}}
                    or n != x["n"]
                ):
                    raise ValueError("subset mismatch")
                states.append(
                    {
                        **ident,
                        "seeds": code,
                        **{
                            k: x[k] for k in ("distance", "weight", "scale", "shift_pp")
                        },
                    }
                )
                for mode in MODES:
                    point, lo, hi = x["methods"][mode]
                    estimates.append(
                        {
                            **ident,
                            "seeds": code,
                            "mode": mode,
                            "point": point,
                            "lo": lo,
                            "hi": hi,
                        }
                    )
        print("audited", t, flush=True)
    groups = []
    by_tag = []
    for mode in MODES:
        for combo in combinations("12345678", 4):
            code = "".join(combo)
            pools = defaultdict(list)
            for (t, p), (actual, n, floor) in labels.items():
                bounds = pred[t + "-" + p][code]["methods"][mode]
                rows = [
                    {"policy": p, "floor": floor, "samples": 4, **metrics(bounds, y, n)}
                    for y in actual
                ]
                for field in ["all", t, m["splits"][t]]:
                    pools[field].extend(rows)
            for field, rows in pools.items():
                result = aggregate(rows)
                for p in m["policies"]:
                    result[p] = mean(
                        r["error"] - r["floor"] for r in rows if r["policy"] == p
                    )
                item = {"group": field, "mode": mode, "seeds": code, **result}
                if field in m["tags"]:
                    by_tag.append(item)
                else:
                    groups.append(item)
    for key, records in [
        ("groups", groups),
        ("workloads", by_tag),
        ("estimates", estimates),
        ("observations", obs),
        ("costs", costs),
        ("states", states),
    ]:
        csv_write(root / f"shift-{key}.csv", records)
    summary = {}
    for field in ("all", "history", "stress", "blind"):
        summary[field] = {}
        for mode in MODES:
            rows = [r for r in groups if r["mode"] == mode and r["group"] == field]
            summary[field][mode] = {
                k: mean(r[k] for r in rows)
                for k in rows[0]
                if k not in ("mode", "seeds", "group")
            }
            summary[field][mode]["passes"] = sum(r["passed"] for r in rows)
        print(field, summary[field]["transfer"], flush=True)
    save(root / "summary.json", summary)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
