"""Train persistence on legacy CPU traces and calibrate on distinct development traces."""

import sys
from itertools import product
from pathlib import Path

from blind_trial import CAPS
from complex_trial import check_grid
from fit4060 import load, save
from joint_model import calibrate, choose, forecast, graph, interval, prior, trace
from ordered_trial import POLICIES, validate_grid, workdir
from tail_score import metrics, summarize


def extract(train, groups, out):
    check_grid(train, "sim")
    links = graph(load(train / "nodes.json"))
    traces = [
        trace(train / "sim" / str(i) / p / str(c), links, c)
        for i, p, c in product((1, 2, 3), POLICIES, CAPS)
    ]
    table = prior(traces)
    dev = {}
    ids = load(train / "protocol.json")["roots"]
    for src in groups:
        m = load(src / "protocol.json")
        ids.extend(k for names in m["tags"].values() for k in names)
        for t, p, c in m["cases"]:
            links = graph(load(src / (t + ".json")))
            rows = [
                trace(workdir(src, "sim", "natural", i, t, p, c), links, c)
                for i in range(1, 6)
            ]
            targets = []
            for i in range(1, 11):
                d = workdir(src, "gpu", "natural", i, t, p, c)
                record = trace(d, links, c, "cuda")
                if record["inputs"] != rows[0]["inputs"]:
                    raise ValueError("pair drift")
                targets.append(record["total"])
            dev[f"{t}-{p}-{c}"] = [rows, targets]
        print("extracted", src, flush=True)
    if len(ids) != len(set(ids)) or set(ids) & {
        s for v in load(out / "protocol.json")["tags"].values() for s in v
    }:
        raise ValueError("overlap")
    save(out / "training.json", {"table": table, "dev": dev, "ids": ids})
    for src in groups:
        for mode in ("sim", "gpu"):
            validate_grid(src, mode)


def fit(out):
    data = load(out / "training.json")
    dev = list(data["dev"].values())
    table = data["table"]
    q = calibrate(dev, table)
    save(
        out / "model.json",
        {"prior": table, "calibration": q, "development": data["ids"]},
    )
    print(table, q, flush=True)
    for mode in ("sym", "asym", "constant"):
        results = []
        for rows, labels in dev:
            used = min(len(rows), choose(rows))
            x = forecast(rows[:used], table)
            results.extend(metrics(interval(x, q, mode), v, x["n"]) for v in labels)
        print(mode, summarize(results), flush=True)


if __name__ == "__main__":
    out, train, *groups = [Path(x).resolve() for x in sys.argv[1:]]
    extract(train, groups, out)
    fit(out)
