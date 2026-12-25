"""Run a closed-loop simulator with no access to GPU responses during replay."""

import json
import sys
from pathlib import Path

from fit4060 import load, save
from holdout import plans
from holdout_run import schedule
from stress import call, run


def replay(folder, port):
    cfg = json.loads(call(port, "server_info"))
    if cfg["device"] != "cpu" or cfg["max_total_num_tokens"] != int(folder.name):
        raise ValueError("server mismatch")
    data = plans(load(folder.parent / "manifest.json"))
    fields = [
        "max_total_num_tokens",
        "chunked_prefill_size",
        "page_size",
        "radix_eviction_policy",
        "max_running_requests",
        "context_length",
        "disable_overlap_schedule",
        "enable_metrics",
    ]
    save(
        folder / "settings.json",
        dict({k: cfg[k] for k in fields}, model=cfg["model_path"], schedule=schedule()),
    )
    for j, (kind, i, cold) in enumerate(schedule()):
        res = run(port, data[4 * i : 4 * i + 4], folder / f"{j}-sim.json", cold=cold)
        print(folder.name, j + 1, kind, round(res["elapsed"], 2), flush=True)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), int(sys.argv[2]))
