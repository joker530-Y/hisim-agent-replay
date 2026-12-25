"""Standalone forecast stage. Use CPU histories and a frozen calibration file."""

import sys
from pathlib import Path

from blind_trial import digest
from complex_trial import seal
from fit4060 import load
from ordered_model import estimate, history, interval
from ordered_trial import validate_grid, verify_files, workdir


def predict(root):
    if (root / "gpu").exists():
        raise ValueError("already revealed")
    verify_files(load(root / "capture.json"))
    validate_grid(root, "sim")
    calibration = load(root / "calibration.json")
    if calibration["model"] != digest("ordered_model.py"):
        raise ValueError("stale calibration")
    m = load(root / "protocol.json")
    preds = {}
    for t, p, c in m["cases"]:
        nodes = load(root / (t + ".json"))
        for mode, n in m["cpu"].items():
            records = [
                history(workdir(root, "sim", mode, i, t, p, c), nodes)
                for i in range(1, n + 1)
            ]
            x = estimate(records)
            x["interval"] = interval(x, calibration[mode + "_margin_pp"])
            preds[f"{mode}-{t}-{p}-{c}"] = x
    seal(root / "predictions.json", preds)
    files = [
        Path(x)
        for x in (
            "ordered_predict.py",
            "ordered_model.py",
            "ordered_calibrate.py",
            "ordered_score.py",
        )
    ]
    files.extend(
        root / f
        for f in ["predictions.json", "capture.json", "sim.seal", "calibration.json"]
    )
    seal(root / "forecast.seal", {str(p): digest(p) for p in files})
    print("predictions sealed", digest(root / "forecast.seal"), flush=True)


if __name__ == "__main__":
    predict(Path(sys.argv[1]).resolve())
