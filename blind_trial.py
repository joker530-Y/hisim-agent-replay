"""Precommit the split, algorithm and test matrix. No scoring during capture."""

import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from fit4060 import load, save
from holdout import EXCLUDE, REV, eligible_windows, plans
from stress import call, run

BASE = Path("runs/eviction-b2YFin/feedback")
CAPS = [49152, 81920, 114688]
FILES = [
    "blind_trial.py",
    "run-blind.sh",
    "stress.py",
    "holdout.py",
    "replay_weka.py",
    "weka_data.py",
    "calibration/kv_probe.py",
    "calibration/step_cost.py",
    "serve-stress.sh",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(out):
    for line in (BASE / "hashes").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        if digest(BASE / Path(p).name) != h:
            raise ValueError(p)
    for name in ["feedback.json", "full-table.json"]:
        shutil.copyfile(BASE / name, out / name)
    cfg = load(BASE.parent / "paired/config.json")
    cfg["predictor"]["database_path"] = str(out.resolve() / "full-table.json")
    save(out / "config.json", cfg)
    seen = {w["key"].split("/")[0] for w in load(BASE / "manifest.json")["windows"]}
    with open("data/events.jsonl") as events:
        candidates = eligible_windows(map(json.loads, events))
    roots = sorted(set(candidates) - seen)
    if len(roots) != 36 or any(r[:8] in EXCLUDE for r in roots):
        raise ValueError("split changed")
    rng = Random(20274060)
    windows = [rng.choice(candidates[r]) for r in roots]
    orders = {}
    for name, seed in [("A", 77123), ("B", 91781)]:
        indices = list(range(len(roots)))
        Random(seed).shuffle(indices)
        orders[name] = [indices[i : i + 4] for i in range(0, len(indices), 4)]
        orders[name].append(orders[name][-1])
    if {tuple(sorted(g)) for g in orders["A"]} & {
        tuple(sorted(g)) for g in orders["B"]
    }:
        raise ValueError("duplicate group")
    trials = ["A1", "B1", "B2", "A2", "A3", "B3"]
    m = {
        "revision": REV,
        "seed": 20274060,
        "order_seeds": [77123, 91781],
        "windows": windows,
        "excluded": sorted(seen) + sorted(EXCLUDE),
        "orders": orders,
        "trials": trials,
        "capacities": CAPS,
        "threshold_pp": {"total": 0.5, "each": 1},
        "primary": "equal mean absolute hit-rate error across waves, matched runs",
        "stability": "both thresholds must hold for every order and repetition",
        "floor": "mean absolute deviation from within-order wave median across GPU repeats",
        "cold_waves": [0],
        "hot_waves": [9],
        "stagger_s": 0.05,
    }
    save(out / "manifest.json", m)
    save(
        out / "freeze.json",
        {
            "code": {f: digest(f) for f in FILES},
            "files": {
                f: digest(out / f)
                for f in [
                    "manifest.json",
                    "feedback.json",
                    "config.json",
                    "full-table.json",
                    "commit.txt",
                ]
            },
        },
    )
    print(
        "split locked",
        len(roots),
        sum(w["length"] for w in windows),
        digest(out / "freeze.json"),
        flush=True,
    )


def check(out):
    f = load(out / "freeze.json")
    for name, h in f["code"].items():
        if digest(name) != h:
            raise ValueError(name)
    for name, h in f["files"].items():
        if digest(out / name) != h:
            raise ValueError(name)


def capture(folder, gpu, sim):
    out = folder.parent
    check(out)
    m = load(out / "manifest.json")
    data = plans(m)
    settings = {
        "max_total_num_tokens": int(folder.name),
        "chunked_prefill_size": 2048,
        "page_size": 1,
        "radix_eviction_policy": "lru",
        "max_running_requests": 4,
        "context_length": 32768,
        "disable_overlap_schedule": True,
        "enable_metrics": True,
    }
    models = []
    for port, device in [(gpu, "cuda"), (sim, "cpu")]:
        cfg = json.loads(call(port, "server_info"))
        if cfg["device"] != device or any(cfg[k] != v for k, v in settings.items()):
            raise ValueError(device)
        models.append(cfg["model_path"])
    if models[0] != models[1]:
        raise ValueError("model mismatch")
    save(folder / "settings.json", dict(settings, model=models[0]))
    with ThreadPoolExecutor(2) as pool:
        for trial in m["trials"]:
            target = folder / trial
            target.mkdir()
            for j, group in enumerate(m["orders"][trial[0]]):
                batch = [data[i] for i in group]
                jobs = [
                    pool.submit(run, p, batch, target / f"{j}-{k}.json", cold=(j == 0))
                    for p, k in [(gpu, "gpu"), (sim, "sim")]
                ]
                elapsed = [round(job.result()["elapsed"], 2) for job in jobs]
                print(folder.name, trial, j + 1, elapsed, flush=True)
            check(out)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(Path(sys.argv[2]))
    else:
        capture(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
