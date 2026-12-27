"""Post-hoc stress check. Hold out both workloads of one earlier experiment at a time."""

import sys
from itertools import combinations
from pathlib import Path

from blind_report import csv_write
from fit4060 import load
from joint_model import quantile
from joint_score import floor_pp
from prop_fit import examples
from prop_model import fitted, interval, predict
from prop_score import aggregate
from tail_score import metrics

EXPERIMENTS = {
    "ordered": ("fork", "join"),
    "tail": ("parallel", "long"),
    "joint": ("fanout", "paired"),
    "streak": ("branches", "overlap"),
}


def calibration(train):
    # Within the six retained workloads, leave one out for scale selection.
    ratios = []
    for tag in sorted({x["tag"] for x in train}):
        tables = fitted([x for x in train if x["tag"] != tag])
        for x in train:
            if x["tag"] == tag:
                y = predict(x, tables)
                ratios.extend(abs(v - y["point"]) / y["scale"] for v in x["targets"])
    return {"q": quantile(ratios, 0.95)}


def history(root):
    data = load(root / "development.json")
    cases = list(examples(data))
    groups = []
    for name, tags in EXPERIMENTS.items():
        train = [c for c in cases if c["tag"] not in tags]
        test = [c for c in cases if c["tag"] in tags]
        if len(test) != 40 or len(train) != 120:
            raise ValueError("wrong grid")
        model = fitted(train)
        params = calibration(train)
        for mode in ("full", "local", "no_tail", "center"):
            for i, subset in enumerate(combinations("12345", 4)):
                records = []
                for case in test[i::5]:
                    y = predict(case, model, mode)
                    bounds = interval(y, params)
                    floor = floor_pp(case["targets"], case["n"])
                    for hit in case["targets"]:
                        records.append(
                            {
                                "policy": case["policy"],
                                "samples": 4,
                                "floor": floor,
                                **metrics(bounds, hit, case["n"]),
                            }
                        )
                summary = aggregate(records)
                for p in sorted({r["policy"] for r in records}):
                    summary[p] = aggregate([r for r in records if r["policy"] == p])[
                        "excess"
                    ]
                groups.append(
                    {
                        "experiment": name,
                        "mode": mode,
                        "samples_used": "".join(subset),
                        **summary,
                    }
                )
    csv_write(root / "prop-history.csv", groups)


if __name__ == "__main__":
    history(Path(sys.argv[1]))
