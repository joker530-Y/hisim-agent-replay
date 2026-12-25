"""Seal the four-policy CPU predictions. No hardware files are opened."""

import sys
from pathlib import Path

from blind_trial import digest
from branch_capture import audit, checked
from branch_model import forecast, history
from branch_sim import jobs
from fit4060 import load, save
from matrix_score import verify


def key(tag, p, c):
    return f"{tag}-{p}-{c}"


def predict(root, stage):
    grid = root / stage
    for name in ("base", "sim", "split"):
        verify(root / f"{name}.sha256")
    if stage == "blind":
        verify(root / "freeze.sha256")
    files = [
        grid / "simulated.json",
        grid / "protocol.json",
        Path("branch_model.py"),
        Path("branch_predict.py"),
    ]
    seals = load(grid / "simulated.json")
    cases = dict.fromkeys(
        (t, p, c) for _, t, p, c in load(grid / "protocol.json")["schedule"]
    )
    predictions = {}
    folder = grid / "forecast"
    folder.mkdir(exist_ok=True)
    for t, p, c in cases:
        m = load(grid / t / "manifest.json")
        traces = {}
        for name in jobs(stage, p):
            work = grid / "cpu" / t / p / str(c) / name
            if checked(work) != seals[str(work.relative_to(grid))]:
                raise ValueError("invalid simulation")
            if load(work / "settings.json")["clock"] != digest(root / f"{name}.json"):
                raise ValueError("clock changed")
            events, batches, _ = audit(work, m, "sim", p)
            traces[name] = history(events, batches)
        ident = key(t, p, c)
        predictions[ident] = forecast(traces)
        save(folder / (ident + ".json"), traces)
        files.append(folder / (ident + ".json"))
        print(ident, [s["order_branch"] for s in predictions[ident]], flush=True)
    save(grid / "predictions.json", predictions)
    files.append(grid / "predictions.json")
    (grid / "predictions.sha256").write_text(
        "".join(f"{digest(f)}  {f}\n" for f in files)
    )
    print("predictions sealed", digest(grid / "predictions.sha256"), flush=True)


if __name__ == "__main__":
    predict(Path(sys.argv[1]).resolve(), sys.argv[2])
