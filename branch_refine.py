"""One additional trajectory only when the intermediate timing band is unresolved."""

import os
import sys
from pathlib import Path

from branch_capture import capture, checked, overlay
from branch_predict import key
from branch_sim import clock
from fit4060 import load, save
from matrix_score import verify


def trigger(waves):
    return any(
        r["mode"] == "within-wave"
        and len(set(r["hits"].values())) == 3
        and max(r["hits"].values()) - min(r["hits"].values()) >= 4096
        for w in waves
        for r in w["rows"]
    )


def plan(root):
    # Bisect the interval of positive clock corrections, with the original
    # (uncorrected) clock retained only as a control.
    cfg = clock(load(root / "feedback.json"), 1.07, 1.0425)
    dest = root / "bridge.json"
    if dest.exists() and cfg != load(dest):
        raise ValueError("bridge clock changed")
    save(dest, cfg)


def refine(root, stage):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    grid = root / stage
    verify(grid / "predictions.sha256")
    verify(root / "base.sha256")
    if stage == "blind":
        verify(root / "freeze.sha256")
    output = load(grid / "predictions.json")
    ov = None
    result = {}
    for tag, p, c in dict.fromkeys(
        (t, p, c) for _, t, p, c in load(grid / "protocol.json")["schedule"]
    ):
        name = key(tag, p, c)
        if not trigger(output[name]):
            continue
        if ov is None:
            ov = overlay(root)
        folder = grid / "cpu" / tag / p / str(c) / "bridge"
        capture(root, stage, tag, p, c, folder, ov, root / "bridge.json")
        result[name] = checked(folder)
    save(grid / "refined.json", result)
    print("refined", list(result), flush=True)


if __name__ == "__main__":
    refine(Path(sys.argv[1]).resolve(), sys.argv[2])
