"""Run MC, deterministic and prospective GPU replicas, keeping scores sealed."""

import json
import sys
from pathlib import Path

from blind_trial import check
from calibration.jitter import fit_profile
from fit4060 import load, save
from holdout import plans
from stress import call, run


def setup(src, dst):
    check(src)
    previous = Path("runs/eviction-b2YFin/paired/81920")
    m = load(src / "manifest.json")
    past = load(previous.parent / "manifest.json")
    if {w["key"][:8] for w in past["windows"]} & {w["key"][:8] for w in m["windows"]}:
        raise ValueError("training overlap")
    save(dst / "profile.json", fit_profile(previous, load(src / "feedback.json")))
    save(
        dst / "plan.json",
        {
            "source": str(src),
            "workers": [101, 202, 303],
            "draws": 12,
            "target": 0.90,
            "capacity": 81920,
            "validation": ["A4", "B4", "B5", "A5", "A6", "B6"],
            "calibration": ["A1", "B1", "A2", "B2", "A3", "B3"],
            "threshold": 1.0,
        },
    )


def replay(dst, port, label):
    config = load(dst.parent / "plan.json")
    src = Path(config["source"])
    data = load(src / "manifest.json")
    prepared = plans(data)
    gpu = label == "gpu"
    server = json.loads(call(port, "server_info"))
    settings = load(src / "81920/settings.json")
    if server["device"] != ("cuda" if gpu else "cpu") or any(
        server["model_path" if k == "model" else k] != v for k, v in settings.items()
    ):
        raise ValueError("backend mismatch")
    save(dst / "settings.json", settings)
    if gpu:
        trials = config["validation"]
    elif label == "base":
        trials = ["A0", "B0"]
    else:
        number = config["workers"].index(int(label))
        trials = [
            f"{name}{i + 1:02}"
            for i in range(number, config["draws"], len(config["workers"]))
            for name in ("AB" if i % 2 == 0 else "BA")
        ]
    for trial in trials:
        folder = dst / trial
        folder.mkdir()
        for j, group in enumerate(data["orders"][trial[0]]):
            result = run(
                port, [prepared[i] for i in group], folder / f"{j}.json", cold=j == 0
            )
            print(trial, j + 1, round(result["elapsed"], 2), flush=True)
    save(dst / "done.json", trials)


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        replay(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
