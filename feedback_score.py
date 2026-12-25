"""Only join GPU responses after all feedback simulations have finished."""

import sys
from pathlib import Path
from shutil import copyfile

from align_eviction import align
from fit4060 import load, save
from holdout_report import CAPS, report
from holdout_run import schedule
from stress import compare


def score(exp):
    dst = exp / "feedback"
    src = exp / "paired"
    if load(dst / "manifest.json") != load(src / "manifest.json"):
        raise ValueError("different windows")
    for cap in CAPS:
        a, b = src / str(cap), dst / str(cap)
        if load(a / "settings.json") != load(b / "settings.json"):
            raise ValueError("backend settings mismatch")
        for j in range(len(schedule())):
            if not (b / f"{j}-sim.json").is_file():
                raise ValueError("missing wave")
    differences = {}
    for cap in CAPS:
        a, b = src / str(cap), dst / str(cap)
        copyfile(a / "gpu.events", b / "gpu.events")
        rows = []
        for j, (kind, group, _) in enumerate(schedule()):
            name = f"{j}-gpu.json"
            copyfile(a / name, b / name)
            rows.append(
                dict(
                    kind=kind,
                    group=group,
                    **compare(load(b / f"{j}-sim.json"), load(b / name)),
                )
            )
        save(b / "results.json", rows)
        differences[cap] = align(b)
    save(exp / "feedback-alignment.json", differences)
    report(dst)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
