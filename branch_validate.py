"""Recount from original RPCs, not the joined event evidence."""

import csv
import sys
from pathlib import Path
from statistics import mean

from blind_trial import digest
from branch_capture import checked
from branch_predict import key
from fit4060 import load, save
from matrix_score import verify


def validate(root, stage):
    grid = root / stage
    for f in ("base", "sim", "split"):
        verify(root / f"{f}.sha256")
    if stage == "blind":
        verify(root / "freeze.sha256")
    for f in ("predictions", "final", "results"):
        verify(grid / f"{f}.sha256")
    hw = load(grid / "hardware.json")
    sim = load(grid / "simulated.json")
    for rel, h in list(hw.items()) + list(sim.items()):
        if checked(grid / rel) != h:
            raise ValueError("capture seal")
    for ident, h in load(grid / "refined.json").items():
        tag, p, c = ident.split("-")
        if checked(grid / "cpu" / tag / p / c / "bridge") != h:
            raise ValueError("refinement seal")
    with (grid / "cells.csv").open() as f:
        scores = {(int(x["round"]), x["case"]): x for x in csv.DictReader(f)}
    final = load(grid / "final.json")
    errors = []
    requests = 0
    for rep, tag, p, c in load(grid / "protocol.json")["schedule"]:
        ident = key(tag, p, c)
        path = grid / "gpu" / str(rep) / tag / p / str(c)
        point = actual = inputs = 0
        for j, wave in enumerate(final[ident]):
            gpu = load(path / "A1" / f"{j}-gpu.json")["rows"]
            cpu = load(
                grid / "cpu" / tag / p / str(c) / "base" / "A1" / f"{j}-sim.json"
            )["rows"]
            for g, s, f in zip(gpu, cpu, wave["rows"], strict=True):
                if not (
                    g["digest"] == s["digest"] == f["digest"]
                    and s["hits"] == f["pred"]["baseline"]
                ):
                    raise ValueError("unpaired raw trace")
                if not 0 <= f["pred"]["refined"] <= g["prompt"]:
                    raise ValueError("bounds")
                inputs += g["prompt"]
                actual += g["hits"]
                point += f["pred"]["refined"]
                requests += 1
        score = scores[rep, ident]
        value = abs(100 * actual / inputs - 100 * point / inputs)
        if abs(value - float(score["error_pp"])) > 1e-10:
            raise ValueError("recount mismatch")
        errors.append(value)
    if len(errors) != (30 if stage == "dev" else 72):
        raise ValueError("missing pairs")
    result = {
        "stage": stage,
        "pairs": len(errors),
        "requests": requests,
        "average": mean(errors),
        "worst": max(errors),
        "passes": sum(x <= 0.8 for x in errors),
        "cpu_runs": len(sim) + len(load(grid / "refined.json")),
        "sealed_prediction": digest(grid / "final.json"),
    }
    print(result)
    save(grid / "recount.json", result)


if __name__ == "__main__":
    validate(Path(sys.argv[1]).resolve(), sys.argv[2])
