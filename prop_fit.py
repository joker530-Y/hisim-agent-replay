"""Leave entire development workloads out when estimating calibration residuals."""

import sys
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from fit4060 import load, save
from joint_model import LOSS, quantile
from joint_score import floor_pp
from prop_model import describe, fitted, interval, predict
from tail_score import metrics, summarize


def examples(data):
    for c in data["data"].values():
        for rows in combinations(c["sim"], 4):
            x = describe(rows, c["policy"])
            x["tag"] = c["tag"]
            x["targets"] = [r["total"] for r in c["gpu"]]
            for k, e in x["events"].items():
                losses = [r["states"][k]["loss"] for r in c["gpu"]]
                e["delta"] = (e["loss"] - mean(losses)) / e["depth"]
                e["change"] = mean(abs(v - median(e["cpu"])) >= LOSS for v in losses)
            yield x


def fit(root):
    data = load(root / "development.json")
    cases = list(examples(data))
    tables = {
        t: fitted([c for c in cases if c["tag"] != t])
        for t in sorted({c["tag"] for c in cases})
    }
    residual = []
    fixed = []
    for x in cases:
        y = predict(x, tables[x["tag"]])
        for hit in x["targets"]:
            residual.append(abs(hit - y["point"]) / y["scale"])
            fixed.append(abs(hit - y["point"]) / y["n"])
    params = {"fixed": quantile(fixed, 0.95), "q": quantile(residual, 0.95)}
    model = {"development": data["ids"], "calibration": params, "tables": fitted(cases)}
    save(root / "model.json", model)
    print(params, "floor", mean(floor_pp(x["targets"], x["n"]) for x in cases))
    for mode in ("full", "local", "generic", "no_tail", "plain", "center"):
        rows = []
        for x in cases:
            y = predict(x, tables[x["tag"]], mode)
            rows.extend(
                metrics(interval(y, params), hit, x["n"]) for hit in x["targets"]
            )
        print(mode, summarize(rows))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
