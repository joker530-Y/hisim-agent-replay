"""Seal all CPU predictions and probe costs before accessing hardware outcomes."""

import json
import sys
import time
from pathlib import Path

from blind_trial import digest
from fit4060 import load, save
from prefix_extract import group, metadata
from prefix_model import predict

ARMS = ("static", "dynamic_raw", "dynamic_local", "dynamic")


def first_flush(path):
    with path.open() as events:
        return next(r["t"] for r in map(json.loads, events) if r["event"] == "flush")


def one(folder, waves, orders, model):
    plan = load(folder / "plan.json")
    src = Path(plan["source"])
    for s in plan["workers"]:
        log = (folder / str(s) / "server.log").read_text()
        for j in (0, 1):
            if f"Runtime clock loaded {s} {j}" not in log:
                raise ValueError((folder, s, j, "state not applied"))
    samples = group(folder, waves, src)
    static = load(Path(plan["prior_features"]))
    if static["workers"] != samples["workers"]:
        raise ValueError("unpaired seeds")
    outputs = {}
    costs = {}
    for arm in ARMS:
        bundle = static if arm == "static" else samples
        variant = {"dynamic_local": "local", "dynamic_raw": "raw"}.get(arm, "full")
        start = time.perf_counter()
        outputs[arm], _ = predict(bundle["draws"], waves, orders, model, variant)
        costs[arm] = time.perf_counter() - start
    probes = [load(folder / f"probe-{j}/manifest.json") for j in (0, 1)]
    # The first probe is before all simulated flushes. The second probe is
    # inside the pilot span, already counted along with inter-order waits.
    first = min(first_flush(folder / str(s) / "trace.events") for s in plan["workers"])
    if not probes[0]["start"] < first < probes[1]["start"]:
        raise ValueError("probe order")
    elapsed = (
        samples["elapsed"]
        + (first - probes[0]["start"])
        + samples["extract"]
        + costs["dynamic"]
    )
    save(folder / "simulated.json", samples)
    save(
        folder / "predicted.json",
        {
            "outputs": outputs,
            "timing": {
                "elapsed_s": elapsed,
                "pilot_s": samples["elapsed"],
                "probes_s": sum(p["elapsed"] for p in probes),
                "extract_s": samples["extract"],
                "forecast_s": costs["dynamic"],
                "static_s": static["elapsed"] + static["extract"] + costs["static"],
            },
        },
    )
    print(folder.name, round(elapsed, 2), flush=True)


def export(root):
    files = [root / "protocol.json"]
    cache = {}
    for name in load(root / "protocol.json")["schedule"]:
        d = root / name
        if not (d / "success").is_file():
            raise ValueError("incomplete window " + name)
        plan = load(d / "plan.json")
        tag = plan["tag"]
        if tag not in cache:
            src = Path(plan["source"])
            cache[tag] = (
                metadata(src),
                load(src / "manifest.json")["orders"],
                load(root / f"{tag}.json")["table"],
            )
            save(root / f"{tag}-spec.json", cache[tag][0])
            files.extend([root / f"{tag}-spec.json", root / f"{tag}.json"])
        if not (d / "predicted.json").exists():
            one(d, *cache[tag])
        files.extend([d / "plan.json", d / "predicted.json", d / "simulated.json"])
        for j in (0, 1):
            files.extend((d / f"probe-{j}").glob("*"))
    save(root / "sealed.json", {str(f.relative_to(root)): digest(f) for f in files})
    print("sealed", digest(root / "sealed.json"))


if __name__ == "__main__":
    export(Path(sys.argv[1]))
