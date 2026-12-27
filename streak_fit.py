"""Offline estimation using disjoint high-pressure development traces only."""

import sys
from pathlib import Path

from branch_capture import checked
from fit4060 import load, save
from joint_model import graph, trace
from ordered_trial import workdir


def extract(folder, sources):
    data = {}
    ids = []
    for src in sources:
        m = load(src / "protocol.json")
        ids.extend(k for group in m["tags"].values() for k in group)
        seals = {key: load(src / (key + ".seal")) for key in ("sim", "gpu")}
        for t in m["tags"]:
            links = graph(load(src / (t + ".json")))
            for tag, p, c in m["cases"]:
                if t != tag or c != 49152:
                    continue
                case = {"tag": t, "policy": p}
                for key, limit in [("sim", 5), ("gpu", 10)]:
                    rows = []
                    for rep in range(1, limit + 1):
                        w = workdir(src, key, "natural", rep, t, p, c)
                        if checked(w) != seals[key][str(w.relative_to(src))]:
                            raise ValueError("development drift")
                        r = trace(w, links, c, "cpu" if key == "sim" else "cuda")
                        if rep == 1 and key == "sim":
                            inputs = r["inputs"]
                        if r.pop("inputs") != inputs:
                            raise ValueError("development input mismatch")
                        rows.append(r)
                    case[key] = rows
                data[t + "-" + p] = case
            print("extracted", t, flush=True)
    if len(set(ids)) != len(ids) or len(data) != 24:
        raise ValueError("training grid")
    save(folder / "development.json", {"ids": ids, "data": data})


def fit(folder):
    from statistics import mean

    from joint_model import quantile
    from joint_score import floor_pp
    from streak_model import band, choose, forecast, prior
    from tail_score import metrics, summarize

    dev = load(folder / "development.json")
    cases = list(dev["data"].values())
    tables = {
        tag: prior(c for c in cases if c["tag"] != tag)
        for tag in sorted({d["tag"] for d in cases})
    }
    errors = []
    fixed = []
    predictions = []
    floors = []
    for case in cases:
        rows, p = case["sim"], case["policy"]
        targets = [r["total"] for r in case["gpu"]]
        x = forecast(rows[: choose(rows, p)], p, tables[case["tag"]])
        predictions.append((x, targets))
        floors.append(floor_pp(targets, x["n"]))
        for y in targets:
            e = y - x["point"]
            errors.append(
                abs(e) / x["radius"] / (1 + x["skew"] if e > 0 else 1 - x["skew"])
            )
            fixed.append(abs(e) / x["n"])
    params = {"fixed": quantile(fixed, 0.95), "q": quantile(errors, 0.95)}
    save(
        folder / "model.json",
        {"prior": prior(cases), "development": dev["ids"], "calibration": params},
    )
    print(params, mean(floors), mean(x["samples"] for x, _ in predictions))
    for constant in (False, True):
        print(
            summarize(
                [
                    metrics(band(x, params, constant), v, x["n"])
                    for x, targets in predictions
                    for v in targets
                ]
            )
        )


if __name__ == "__main__":
    folder, *sources = map(Path, sys.argv[1:])
    if sources:
        extract(folder, sources)
    fit(folder)
