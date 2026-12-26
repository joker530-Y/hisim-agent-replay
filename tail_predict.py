"""Seal predictions for all variants prior to any hardware replay."""

import sys
from pathlib import Path

from blind_trial import digest
from complex_trial import seal
from fit4060 import load
from ordered_model import estimate, history, interval
from ordered_trial import validate_grid, verify_files, workdir
from tail_model import bands, features, observe, predict


def freeze(root):
    if (root / "gpu").exists():
        raise ValueError("labels already available")
    m = load(root / "protocol.json")
    model = load(root / "model.json")
    if set(model["development"]) & {x for group in m["tags"].values() for x in group}:
        raise ValueError("overlap")
    files = [
        Path(n)
        for n in [
            "tail_model.py",
            "tail_predict.py",
            "tail_score.py",
            "tail_fit.py",
            "ordered_model.py",
            "visibility_model.py",
            "presets/4060/ordered.json",
        ]
    ]
    files.extend(root / n for n in ["model.json", "capture.json"])
    seal(
        root / "locked.json",
        {
            "files": {str(f): digest(f) for f in files},
            "primary": "bounded",
            "criteria": "equal mean over 16x10; MAE <= 0.3 pp, 95% coverage, compare mean width to constant calibration. Symmetric half-width capped at the global calibrated radius.",
        },
    )


def forecast(root):
    if (root / "gpu").exists():
        raise ValueError("already evaluated")
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "locked.json")["files"])
    validate_grid(root, "sim")
    m = load(root / "protocol.json")
    model = load(root / "model.json")
    old = load(Path("presets/4060/ordered.json"))
    out = {}
    nodes = {t: load(root / (t + ".json")) for t in m["tags"]}
    for t, p, c in m["cases"]:
        key = f"{t}-{p}-{c}"
        dirs = [workdir(root, "sim", "natural", i, t, p, c) for i in range(1, 6)]
        x = features([observe(w, "sim", nodes[t]) for w in dirs])
        y = predict(x, model["risk"])
        v = bands(y, model["q"])
        previous = estimate([history(w, nodes[t]) for w in dirs])
        if previous["inputs"] != x["inputs"]:
            raise ValueError("baseline mismatch")
        v["previous"] = [
            previous["point"],
            *interval(previous, old["natural_margin_pp"]),
        ]
        v["raw"] = [y["center"], min(x["totals"]), max(x["totals"])]
        a, b = v["full"], v["constant"]
        v["bounded"] = [a[0], max(a[1], b[1]), min(a[2], b[2])]
        out[key] = {"x": x, "y": y, "intervals": v}
        print(key, "ready", flush=True)
    seal(root / "predictions.json", out)
    files = {
        **load(root / "locked.json")["files"],
        **{
            str(root / n): digest(root / n)
            for n in ["sim.seal", "predictions.json", "locked.json"]
        },
    }
    seal(root / "forecast.seal", files)
    print("sealed", digest(root / "forecast.seal"), flush=True)


if __name__ == "__main__":
    r = Path(sys.argv[1]).resolve()
    for action in sys.argv[2:]:
        {"freeze": freeze, "predict": forecast}[action](r)
