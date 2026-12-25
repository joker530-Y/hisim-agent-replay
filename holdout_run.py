"""Run frozen windows on two independent servers concurrently."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fit4060 import load, save
from holdout import plans
from stress import call, compare, run


def schedule():
    # Fixed pre-test order. The final stream wave repeats the preceding working set.
    return (
        [("initial", 0, True)]
        + [("stream", i, False) for i in range(1, 8)]
        + [("hot", 7, False), ("cold", 2, True), ("cold", 6, True)]
    )


def replay(folder, ports, limit=None, control=None):
    data = plans(load(folder.parent / "manifest.json"))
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
    backends = ["gpu", "sim"]
    if control is not None:
        ports = [*ports, control]
        backends.append("control")
    for port, backend in zip(ports, backends, strict=True):
        device = "cuda" if backend == "gpu" else "cpu"
        cfg = json.loads(call(port, "server_info"))
        if cfg["device"] != device or any(cfg[k] != v for k, v in settings.items()):
            raise ValueError(device)
        models.append(cfg["model_path"])
    if len(set(models)) != 1:
        raise ValueError(models)
    trials = schedule()[:limit]
    save(folder / "settings.json", dict(settings, model=models[0], schedule=trials))
    scores = []
    controls = []
    with ThreadPoolExecutor(len(ports)) as pool:
        for j, (kind, i, cold) in enumerate(trials):
            print(folder.name, j, kind, i, flush=True)
            futures = [
                pool.submit(
                    run, p, data[4 * i : 4 * i + 4], folder / f"{j}-{k}.json", cold=cold
                )
                for p, k in zip(ports, backends, strict=True)
            ]
            gpu, sim, *extra = [f.result() for f in futures]
            if extra:
                controls.append(dict(kind=kind, group=i, **compare(extra[0], gpu)))
                save(folder / "control-results.json", controls)
            r = dict(kind=kind, group=i, **compare(sim, gpu))
            scores.append(r)
            save(folder / "results.json", scores)
            print(
                round(r["error_pp"], 4),
                r["gpu_hits"],
                r["sim_hits"],
                round(gpu["elapsed"], 1),
                flush=True,
            )


if __name__ == "__main__":
    replay(
        Path(sys.argv[1]),
        list(map(int, sys.argv[2:4])),
        int(sys.argv[4]) if len(sys.argv) > 4 else None,
        int(sys.argv[5]) if len(sys.argv) > 5 else None,
    )
