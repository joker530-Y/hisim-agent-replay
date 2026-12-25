"""Freeze the repeated hardware workload before looking at its outcomes."""

import shutil
import sys
from pathlib import Path
from random import Random

from fit4060 import load, save
from matrix_score import verify


def setup(root, previous):
    verify(previous / "inputs.sha256")
    verify(previous / "results.sha256")
    for f in ["commit.txt", "feedback.json", "full-table.json"]:
        shutil.copyfile(previous / f, root / f)
    cfg = load(previous / "config.json")
    cfg["predictor"]["database_path"] = str(root / "full-table.json")
    save(root / "config.json", cfg)
    for tag in ("mixed", "long"):
        dest = root / "dev" / tag
        dest.mkdir(parents=True)
        shutil.copyfile(
            previous / ("r1-" + tag) / "manifest.json", dest / "manifest.json"
        )
    cases = [
        ("mixed", "priority", 49152),
        ("mixed", "priority", 81920),
        ("long", "lru", 81920),
    ]
    schedule = []
    for i in range(1, 11):
        Random(70100 + i).shuffle(cases)
        schedule.extend((i, *case) for case in cases)
    save(
        root / "dev/protocol.json",
        {
            "schedule": schedule,
            "source": str(previous),
            "role": "development only, repeat three known nonzero cases, no target hardware data read by CPU",
        },
    )


if __name__ == "__main__":
    setup(*map(Path, sys.argv[1:]))
