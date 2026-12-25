"""Time calibration, parameter selection and ablations use only the old complex DAG."""

import sys
from itertools import product
from pathlib import Path

from blind_report import csv_write
from blind_trial import digest
from complex_trial import seal, verify
from fit4060 import load
from visibility_model import forecast
from visibility_predict import build, plans
from visibility_score import evaluate, labels, measure, report


def choose(data, truth):
    search = []
    for strength, joint, trust in product(
        [0.25, 1.0, 4.0], [1.0, 3.0, 6.0], [0.1, 0.25, 0.5, 1.0]
    ):
        params = {"strength": strength, "joint": joint, "trust": trust}
        rows = []
        for key, features in data.items():
            result = forecast(
                features, shared=True, chunked=True, parent=True, **params
            )
            votes = {k: r["hits"] for k, r in result.items()}
            rows.extend(measure(votes, t) for t in truth[key])
        metrics = report(rows)
        objective = (
            metrics["mean"] / 0.05
            + metrics["request"] / 0.3
            + metrics["worst"] / 0.5
            + (100 - metrics["pass_rate"]) / 10
        )
        search.append({**params, "loss": objective, **metrics})
    best = min(search, key=lambda r: r["loss"])
    return {k: best[k] for k in ("strength", "joint", "trust")}, search


def freeze(root):
    old = Path(load(root / "split.json")["development"])
    if any((root / tag / "gpu").exists() for tag in ["fork", "join"]):
        raise ValueError("already revealed")
    truth = labels(old)
    data = build(root / "dev")
    raw = build(old)
    for tag in ("fork", "join"):
        folder = root / tag
        verify(folder)
        if (folder / "sim").exists():
            raise ValueError("already started")
        # Choose the historical production clock before the first blind prediction.
        file = folder / "feedback.json"
        frozen = load(folder / "freeze.json")
        if digest(file) != digest(old / "feedback.json"):
            seal(folder / "setup.json", frozen)
            file.write_bytes((old / "feedback.json").read_bytes())
            frozen[str(file)] = digest(file)
            frozen[str(folder / "setup.json")] = digest(folder / "setup.json")
            from fit4060 import save

            save(folder / "freeze.json", frozen)
        verify(folder)
    params, search = choose(raw, truth)
    csv_write(root / "search.csv", search)
    dev = []
    for label, source in [("previous", raw), ("calibrated", data)]:
        preds = {key: plans(v, params) for key, v in source.items()}
        rs, *_ = evaluate("dev", preds, truth)
        seal(root / (label + "-dev.json"), preds)
        dev.extend(
            {"clock": label, "method": name, **report(rows)}
            for name, rows in rs.items()
        )
    csv_write(root / "dev.csv", dev)
    files = [
        Path(name)
        for name in [
            "visibility_setup.py",
            "visibility_model.py",
            "visibility_predict.py",
            "visibility_freeze.py",
            "visibility_score.py",
            "run-visibility.sh",
        ]
    ]
    files.extend(
        root / f
        for f in [
            "split.json",
            "timing.json",
            "search.csv",
            "dev.csv",
            "calibrated.json",
            "calibrated-dev.json",
            "previous-dev.json",
            "dev/sim.json",
            "dev/freeze.json",
            "fork/freeze.json",
            "join/freeze.json",
        ]
    )
    seal(
        root / "locked.json",
        {
            "params": params,
            "blind": ["fork", "join"],
            "files": {str(f): digest(f) for f in files},
            "main": "full",
            "scheme": "fixed forecast from three CPU scenarios vs each of three GPU repetitions, equal mean across 72 cells",
            "targets": {"mean": 0.05, "worst": 0.5, "request": 0.3, "pass_at_05": 98},
        },
    )
    print("frozen", params, digest(root / "locked.json"))


if __name__ == "__main__":
    freeze(Path(sys.argv[1]).resolve())
