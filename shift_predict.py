"""Freeze state-transfer models before the natural-concurrency GPU runs."""

import sys
import time
from itertools import combinations
from pathlib import Path

from blind_trial import digest
from branch_capture import checked
from complex_trial import seal
from fit4060 import load
from joint_model import graph
from ordered_trial import validate_grid, verify_files, workdir
from prop_events import decorate
from shift_model import MODES, candidates


def select_model(models, t, roots):
    model = models.get(t, models["default"])
    if set(model["roots"]) & set(roots) or any(r["tag"] == t for r in model["bank"]):
        raise ValueError("target in source calibration data")
    return model


def freeze(root):
    if (root / "gpu").exists():
        raise ValueError("outcomes already exist")
    files = [
        Path(n + ".py")
        for n in (
            "shift_model",
            "shift_fit",
            "shift_extract",
            "shift_predict",
            "shift_score",
            "prop_events",
            "prop_model",
            "prop_fit",
            "prop_score",
            "prop_predict",
            "joint_model",
            "joint_score",
            "streak_model",
            "tail_score",
            "visibility_model",
        )
    ]
    files.extend([root / "capture.json", root / "model.json"])
    seal(
        root / "locked.json",
        {
            "files": {str(x): digest(x) for x in files},
            "primary": "transfer",
            "modes": list(MODES),
            "splits": ["all", "history", "blind", "stress"],
            "first": "1234",
            "strict": "per quartet: <=0.15 excess overall and <=0.30 per policy, coverage >=95%, <=4 samples. Pass at least 63/70.",
        },
    )


def generate(root, control):
    if (root / "gpu").exists():
        raise ValueError("GPU outcomes available")
    verify_files(load(root / "capture.json"))
    locked = load(root / "locked.json")
    verify_files(locked["files"])
    m = load(root / "protocol.json")
    models = load(root / "model.json")
    if control:
        validate_grid(root, "sim")
    else:
        seals = load(root / "four.seal")
    out = {}
    for t, roots in m["tags"].items():
        model = select_model(models, t, roots)
        links = graph(load(root / (t + ".json")))
        for tag, p, c in m["cases"]:
            if tag != t:
                continue
            rows = {}
            for i in range(1, 9 if control else 5):
                w = workdir(root, "sim", "natural", i, t, p, c)
                if not control and checked(w) != seals[str(w.relative_to(root))]:
                    raise ValueError("CPU drift")
                rows[i] = decorate(w, links, p)
            out[t + "-" + p] = {
                "".join(map(str, group)): candidates(
                    [rows[i] for i in group], p, model, control
                )
                for group in combinations(rows, 4)
            }
        print("predicted", t, flush=True)
    if control:
        seal(root / "predictions.json", out)
        seal(
            root / "forecast.seal",
            {
                **locked["files"],
                **{
                    str(root / f): digest(root / f)
                    for f in ["locked.json", "sim.seal", "predictions.json"]
                },
            },
        )
        print(
            "sealed", time.strftime("%F %T"), digest(root / "forecast.seal"), flush=True
        )
    else:
        seal(root / "cpu-only.json", out)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for mode in sys.argv[2:]:
        if mode == "freeze":
            freeze(root)
        elif mode in ("cpu", "predict"):
            generate(root, mode == "predict")
        else:
            raise ValueError(mode)
