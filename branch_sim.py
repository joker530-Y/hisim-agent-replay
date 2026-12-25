"""Run HiSim CPU timing scenarios, never opening a reference trace."""

import fcntl
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from branch_capture import capture, checked, overlay
from fit4060 import load, save
from matrix_score import verify

# Ranges chosen on the previous development study. They apply to every trace.
CLOCKS = {"base": (1.0, 1.0), "central": (1.045, 1.025), "slow": (1.095, 1.06)}


def clock(frozen, prefill, decode):
    model = dict(frozen)
    for k in ("base", "tail", "mixed", "slope"):
        model[k] *= prefill
    overhead = model["decode_cost"]
    model["decode"] = [(v + overhead) * decode - overhead for v in model["decode"]]
    return model


def models(root):
    for name, (p, d) in CLOCKS.items():
        path = root / f"{name}.json"
        data = clock(load(root / "feedback.json"), p, d)
        if path.exists():
            if data != load(path):
                raise ValueError("clock drift")
        else:
            save(path, data)


def jobs(stage, p):
    # Non-target policies keep the frozen baseline in the blind run.
    return list(CLOCKS) if p in ("lru", "priority") else ["base"]


def simulate(root, stage):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    lock = (root / "cpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify(root / "base.sha256")
    if stage == "blind":
        verify(root / "freeze.sha256")
    grid = root / stage
    models(root)
    ov = overlay(root)
    order = dict.fromkeys(
        (t, p, c) for _, t, p, c in load(grid / "protocol.json")["schedule"]
    )
    seals = {}
    with ThreadPoolExecutor(3) as pool:
        for tag, p, c in order:
            paths = {
                name: grid / "cpu" / tag / p / str(c) / name for name in jobs(stage, p)
            }
            tasks = [
                pool.submit(
                    capture, root, stage, tag, p, c, where, ov, root / f"{name}.json"
                )
                for name, where in paths.items()
            ]
            for task in tasks:
                task.result()
            for where in paths.values():
                seals[str(where.relative_to(grid))] = checked(where)
    verify(root / "base.sha256")
    if stage == "blind":
        verify(root / "freeze.sha256")
    save(grid / "simulated.json", seals)
    print("sealed", len(seals))


if __name__ == "__main__":
    simulate(Path(sys.argv[1]).resolve(), sys.argv[2])
