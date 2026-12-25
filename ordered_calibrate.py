"""Calibrate only on the older pair of development trees. No current labels."""

import sys
from itertools import product
from pathlib import Path

from blind_trial import CAPS, digest
from complex_trial import check_grid, seal
from fit4060 import load
from matrix_trial import POLICIES
from ordered_model import calibrate, estimate, history


def calibrate_dev(dev, root):
    if (root / "gpu").exists():
        raise ValueError("already revealed")
    for k in ("sim", "gpu"):
        check_grid(dev, k)
    m = load(dev / "protocol.json")
    ids = [x for tags in load(root / "protocol.json")["tags"].values() for x in tags]
    if set(m["roots"]) & set(ids):
        raise ValueError("trace overlap")
    nodes = load(dev / "nodes.json")
    residuals = {}
    for p, c in product(POLICIES, CAPS):
        x = estimate(
            [history(dev / "sim" / str(i) / p / str(c), nodes) for i in (1, 2, 3)]
        )
        out = []
        for i in (1, 2, 3):
            t = load(dev / "gpu" / str(i) / p / str(c) / "result.json")
            rs = [r for r in t["timeline"] if "rid" in r]
            if x["inputs"] != {r["id"]: [r["digest"], r["prompt"]] for r in rs}:
                raise ValueError("development mismatch")
            actual = sum(r["hits"] for r in rs)
            out.append(100 * max(0, x["lo"] - actual, actual - x["hi"]) / x["n"])
        residuals[f"{p}-{c}"] = max(out)
    margin = calibrate(list(residuals.values()))
    seal(
        root / "calibration.json",
        {
            "roots": m["roots"],
            "dev": digest(dev / "gpu.json"),
            "residuals": residuals,
            "natural_margin_pp": margin,
            "fixed_margin_pp": 0,
            "model": digest("ordered_model.py"),
        },
    )
    print("natural margin", margin)


if __name__ == "__main__":
    calibrate_dev(*[Path(x).resolve() for x in sys.argv[1:]])
