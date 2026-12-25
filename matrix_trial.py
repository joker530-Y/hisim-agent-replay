"""Matched 4-policy Weka trials with a frozen CPU clock. No GPU labels feed the simulator."""

import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from blind_trial import CAPS, check, digest
from fit4060 import load, save
from holdout import plans
from stress import call, run

POLICIES = {
    "lru": {},
    "slru": {"protected_threshold": 2},
    "tlru": {"threshold": 8192, "next_prompt_estimate": 1024},
    "priority": {},
}


def freeze(root, src):
    check(src)
    if (root / "manifest.json").exists():
        raise ValueError("already frozen")
    for name in ("feedback.json", "full-table.json"):
        shutil.copyfile(src / name, root / name)
    cfg = load(src / "config.json")
    cfg["predictor"]["database_path"] = str(root.resolve() / "full-table.json")
    save(root / "config.json", cfg)
    old = load(src / "manifest.json")
    m = {k: old[k] for k in ("revision", "windows", "stagger_s", "seed", "capacities")}
    m["trials"] = ["A1"]
    m["orders"] = {"A": old["orders"]["A"]}
    m["policies"] = POLICIES
    m["priority_by_slot"] = [i % 4 for i in range(len(m["windows"]))]
    m["threshold_pp"] = {"mean": 1, "worst": 3}
    m["primary"] = (
        "100 * abs(sum(cpu hits)-sum(gpu hits))/sum(input) per policy x capacity, equal mean over complete grid"
    )
    m["clock"] = (
        "frozen feedback.json, one CPU trajectory per cell, no probability correction"
    )
    schedule = [(p, c) for p in POLICIES for c in CAPS]
    Random(20271224).shuffle(schedule)
    m["schedule"] = schedule
    data = prepared(m)
    m["requests"] = [[spec for spec, _ in plan] for plan in data]
    save(root / "manifest.json", m)


def prepared(m):
    data = plans(m)
    for plan, priority in zip(data, m["priority_by_slot"], strict=True):
        for j, (spec, body) in enumerate(plan):
            payload = json.loads(body)
            payload["priority"] = priority
            body = json.dumps(payload, separators=(",", ":")).encode()
            plan[j] = (
                dict(spec, priority=priority, digest=hashlib.sha256(body).hexdigest()),
                body,
            )
    return data


def settings(m, policy, cap):
    return dict(
        max_total_num_tokens=cap,
        chunked_prefill_size=2048,
        page_size=1,
        radix_eviction_policy=policy,
        radix_eviction_policy_config=m["policies"][policy],
        max_running_requests=4,
        context_length=32768,
        disable_overlap_schedule=True,
        enable_metrics=True,
        enable_priority_scheduling=False,
    )


def capture(folder, gpu, sim):
    m = load(folder.parents[1] / "manifest.json")
    data = prepared(m)
    if [[s for s, _ in plan] for plan in data] != m["requests"]:
        raise ValueError("trace mismatch")
    expected = settings(m, folder.parent.name, int(folder.name))
    model = None
    for port, device in ((gpu, "cuda"), (sim, "cpu")):
        cfg = json.loads(call(port, "server_info"))
        for k, v in dict(expected, device=device).items():
            actual = cfg[k]
            if k == "radix_eviction_policy_config" and actual is None:
                actual = {}
            if actual != v:
                raise ValueError((device, k, actual, v))
        if model and model != cfg["model_path"]:
            raise ValueError("model mismatch")
        model = cfg["model_path"]
        save(
            folder / f"{device}.json",
            {
                k: cfg[k]
                for k in [*expected, "device", "model_path", "dtype", "random_seed"]
            },
        )
    save(folder / "settings.json", dict(expected, model=model))
    with ThreadPoolExecutor(2) as pool:
        for trial in m["trials"]:
            target = folder / trial
            target.mkdir()
            for j, group in enumerate(m["orders"][trial[0]]):
                batch = [data[i] for i in group]
                jobs = [
                    pool.submit(run, p, batch, target / f"{j}-{k}.json", cold=j == 0)
                    for p, k in ((gpu, "gpu"), (sim, "sim"))
                ]
                elapsed = [round(job.result()["elapsed"], 2) for job in jobs]
                print(
                    folder.parent.name, folder.name, trial, j + 1, elapsed, flush=True
                )


if __name__ == "__main__":
    action, dest, *args = sys.argv[1:]
    root = Path(dest)
    if action == "freeze":
        freeze(root, Path(args[0]))
    elif action == "schedule":
        m = load(root / "manifest.json")
        for p, c in m["schedule"]:
            print(p, c, json.dumps(m["policies"][p], separators=(",", ":")))
    elif action == "capture":
        capture(root, *map(int, args))
    else:
        raise ValueError(action)
