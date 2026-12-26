"""Offline training on the complex development run and older natural controls."""

import sys
from itertools import product
from pathlib import Path

from blind_trial import CAPS
from complex_trial import check_grid
from fit4060 import load, save
from ordered_trial import POLICIES, validate_grid, workdir
from tail_model import bands, calibrate, features, fit_risk, observe, predict


def records(src, ordered):
    out = {}
    for k in ["sim", "gpu"]:
        if ordered:
            validate_grid(src, k)
        else:
            check_grid(src, k)
    m = load(src / "protocol.json")
    for tag, p, c in m["cases"] if ordered else product(["nodes"], POLICIES, CAPS):
        nodes = load(src / (tag + ".json"))
        groups = []
        for k in ["sim", "gpu"]:
            n = (5 if k == "sim" else 10) if ordered else 3
            rows = []
            for i in range(1, n + 1):
                d = (
                    workdir(src, k, "natural", i, tag, p, c)
                    if ordered
                    else src / k / str(i) / p / str(c)
                )
                rows.append(observe(d, k, nodes))
            groups.append(rows)
        x = features(groups[0])
        for row in groups[1]:
            if {j: [r["digest"], r["prompt"]] for j, r in row.items()} != x["inputs"]:
                raise ValueError("unpaired")
        out[f"{tag}-{p}-{c}"] = [x, groups[1]]
    return out


def fit(root, dev, cal):
    prior = load(dev / "protocol.json")["roots"]
    names = load(cal / "protocol.json")["tags"]
    used = prior + [k for v in names.values() for k in v]
    if len(used) != len(set(used)) or set(used) & {
        x for group in load(root / "protocol.json")["tags"].values() for x in group
    }:
        raise ValueError("overlap")
    for stem, src, flag in [("training", dev, False), ("validation", cal, True)]:
        target = root / (stem + ".json")
        save(target, records(src, flag))
        print(stem, flush=True)
    train = load(root / "training.json")
    data = load(root / "validation.json")
    risk = fit_risk(train.values())
    q = calibrate(data.values(), risk)
    print(risk, q)
    save(root / "model.json", {"risk": risk, "q": q, "development": used})
    for k, (x, ys) in data.items():
        p = predict(x, risk)
        a = bands(p, q)["full"]
        actual = [sum(r["hits"] for r in y.values()) for y in ys]
        print(
            k,
            round(p["sigma"]),
            round((a[2] - a[1]) * 100 / x["n"], 3),
            sum(a[1] <= v <= a[2] for v in actual),
            sum(r["event"] for y in ys for r in y.values()),
        )


if __name__ == "__main__":
    fit(*(Path(p).resolve() for p in sys.argv[1:]))
