"""Scoring only. Trace request-level phase alignment and timing bias after sealing."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from fit4060 import load, phase, samples
from runtime_clock import ratio
from runtime_probe import base


def diagnose(root):
    if not (root / "summary.json").exists():
        raise ValueError("score the sealed run first")
    bins = defaultdict(list)
    rows = []
    for name in load(root / "protocol.json")["schedule"]:
        d = root / name
        plan = load(d / "plan.json")
        model = load(Path(plan["source"]) / "feedback.json")
        draws = load(d / "simulated.json")["draws"]
        with (d / "gpu/combined.events").open("rb") as f:
            for j, (a, b) in enumerate(load(d / "gpu/slices.json")):
                f.seek(a)
                lines = f.read(b - a).decode().splitlines()
                arrivals = {
                    x["rid"]: x["refresh"] % 32
                    for x in map(json.loads, lines)
                    if x["event"] == "arrival"
                }
                state = load(d / f"probe-{j}/state.json")
                for shape, dt in samples(lines, set(arrivals)):
                    if phase(shape) != "decode":
                        continue
                    old = base(model, shape)
                    new = old * ratio(state, shape, True)
                    bins[(plan["tag"], len(shape))].append((dt, old, new))
                trial = plan["validation"][j]
                for w in range(10):
                    key = f"{trial[0]}-{w + 1}"
                    actual = load(d / "gpu" / trial / f"{w}.json")["rows"]
                    for i, r in enumerate(actual):
                        sim = [draw[key][i] for draw in draws]
                        if "phase" not in sim[0]:
                            continue
                        rows.append(
                            {
                                "window": name,
                                "key": key,
                                "request": i,
                                "turn": r["turn"],
                                "phase_gpu": arrivals[r["rid"]],
                                "hits_gpu": r["hits"],
                                "phase_sim": " ".join(str(x["phase"]) for x in sim),
                                "hits_sim": " ".join(str(x["hit"]) for x in sim),
                                "wrong_majority": int(
                                    sum(
                                        (x["hit"] == 0) != (r["hits"] == 0) for x in sim
                                    )
                                    >= 2
                                ),
                            }
                        )
    csv_write(root / "phase-alignment.csv", rows)
    metrics = []
    for (tag, n), data in sorted(bins.items()):
        metrics.append(
            {
                "tag": tag,
                "concurrency": n,
                "steps": len(data),
                "actual_ms": mean(x[0] for x in data) * 1000,
                "frozen_ms": mean(x[1] for x in data) * 1000,
                "probe_ms": mean(x[2] for x in data) * 1000,
                "fixed_mae_ms": 1000 * mean(abs(y - x) for x, y, _ in data),
                "probe_mae_ms": 1000 * mean(abs(z - x) for x, _, z in data),
            }
        )
    csv_write(root / "decode-concurrency.csv", metrics)


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]))
