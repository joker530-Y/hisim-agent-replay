"""Worker barrier: new independent probe before each 10-wave order."""

import json
import os
import sys
import time
from pathlib import Path

from fit4060 import load, save
from holdout import plans
from runtime_probe import probe
from stress import call, run


def wait_for(paths, seconds=360):
    deadline = time.monotonic() + seconds
    while not all(p.is_file() for p in paths):
        if time.monotonic() > deadline:
            raise TimeoutError(paths)
        time.sleep(0.15)


def client(dst, port, label):
    root = dst.parent
    plan = load(root / "plan.json")
    src = Path(plan["source"])
    gpu = label == "gpu"
    server = json.loads(call(port, "server_info"))
    settings = load(src / "81920/settings.json")
    if server["device"] != ("cuda" if gpu else "cpu") or any(
        server["model_path" if k == "model" else k] != v for k, v in settings.items()
    ):
        raise ValueError("inconsistent serving parameters")
    save(dst / "settings.json", settings)
    data = load(src / "manifest.json")
    prepared = plans(data)
    if gpu:
        names = plan["validation"]
        trace = Path(os.environ["CACHE_EVENTS"])
        model = load(src / "feedback.json")
        profile = load(root / "profile.json")
        live = Path(os.environ["RUNTIME_CALIBRATION"])
    else:
        i = plan["workers"].index(int(label))
        names = [f"{k}{i + 1:02}" for k in ("AB" if i % 2 == 0 else "BA")]
    spans = []
    for j, name in enumerate(names):
        if gpu:
            wait_for([root / str(s) / f"ready-{j}" for s in plan["workers"]])
            state = probe(root / f"probe-{j}", port, model, profile, trace, j)
            temp = live.with_suffix(".part")
            save(temp, state)
            temp.replace(live)
            start = trace.stat().st_size
            (root / f"calibrated-{j}").touch()
        else:
            (dst / f"ready-{j}").touch()
            wait_for([root / f"calibrated-{j}"])
        folder = dst / name
        folder.mkdir()
        for w, slots in enumerate(data["orders"][name[0]]):
            row = run(
                port, [prepared[s] for s in slots], folder / f"{w}.json", cold=w == 0
            )
            print(name, w + 1, round(row["elapsed"], 2), flush=True)
        if gpu:
            spans.append([start, trace.stat().st_size])
    if gpu:
        save(dst / "slices.json", spans)
    save(dst / "done.json", names)


if __name__ == "__main__":
    client(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
