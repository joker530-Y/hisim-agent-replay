"""Two-stage CPU replay using the frozen simulator and jitter implementation."""

import sys
import time
from pathlib import Path

from adaptive import schedule
from budget_predict import read_rates, specs_for
from fit4060 import load, save
from holdout import plans
from risk_run import replay
from stress import run


def pilot_samples(root, plan, waves):
    samples = {"A": [], "B": []}
    for i, label in enumerate(plan["workers"], 1):
        for name, values in samples.items():
            rates, _ = read_rates(root / str(label), f"{name}{i:02}", waves)
            values.append(rates)
    return samples


def worker(dst, port, label):
    root = dst.parent
    plan = load(root / "plan.json")
    idx = plan["workers"].index(int(label))
    replay(dst, port, label)
    (dst / "pilot.ready").touch()
    deadline = time.monotonic() + 180
    while not all((root / str(x) / "pilot.ready").exists() for x in plan["workers"]):
        if time.monotonic() > deadline:
            raise TimeoutError("missing pilot")
        time.sleep(0.1)
    jobs = schedule(pilot_samples(root, plan, specs_for(plan)))
    save(dst / "dispatch.json", jobs)
    if idx >= len(jobs):
        return
    data = load(Path(plan["source"]) / "manifest.json")
    prepared = plans(data)
    trial = jobs[idx]
    folder = dst / trial
    folder.mkdir()
    for j, group in enumerate(data["orders"][trial[0]]):
        result = run(
            port, [prepared[i] for i in group], folder / f"{j}.json", cold=j == 0
        )
        print(trial, j + 1, round(result["elapsed"], 2), flush=True)
    save(dst / "done.json", load(dst / "done.json") + [trial])


if __name__ == "__main__":
    worker(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
