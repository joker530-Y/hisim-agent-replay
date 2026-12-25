"""Verify complete replay and export predictions. No target hardware results."""

import sys
from pathlib import Path

from adaptive import predict, schedule
from adaptive_bag import aggregate
from adaptive_worker import pilot_samples
from budget_predict import read_rates, specs_for, trace_times
from fit4060 import load, save
from risk_report import verify


def export(root):
    plan = load(root / "plan.json")
    waves = specs_for(plan)
    source = Path(plan["source"])
    settings = load(source / "81920/settings.json")
    orders = load(source / "manifest.json")["orders"]
    if (
        set(orders) != {"A", "B"}
        or len(plan["workers"]) != 3
        or settings["max_total_num_tokens"] != 81920
    ):
        raise ValueError("unexpected replay configuration")
    pilot = pilot_samples(root, plan, waves)
    jobs = schedule(pilot)
    samples = {k: list(v) for k, v in pilot.items()}
    records = {}
    for idx, worker in enumerate(plan["workers"]):
        folder = root / str(worker)
        log = (folder / "server.log").read_text()
        if (
            load(folder / "settings.json") != settings
            or f"Block jitter enabled {worker}" not in log
            or "RTX4060 step model active True" not in log
        ):
            raise ValueError("unexpected simulator")
        trials = verify(folder, waves)
        expected = [f"{k}{idx + 1:02}" for k in ("AB" if idx % 2 == 0 else "BA")]
        if (
            trials != expected + jobs[idx : idx + 1]
            or load(folder / "dispatch.json") != jobs
        ):
            raise ValueError("incorrect worker dispatch")
        times = trace_times(folder / "trace.events", trials)
        for trial in trials:
            rates, work = read_rates(folder, trial, waves)
            start, end = times[trial]
            records[trial] = {
                "worker": worker,
                "start": start,
                "end": end,
                "work": work,
                "rates": rates,
            }
            if trial in jobs:
                samples[trial[0]].append(rates)
    save(root / "records.json", records)
    outputs = {}
    for tag, draws in [("fixed3", pilot), ("adaptive", samples)]:
        included = [
            r for name, r in records.items() if tag == "adaptive" or name not in jobs
        ]
        elapsed = max(r["end"] for r in included) - min(r["start"] for r in included)
        work = sum(r["work"] for r in included)
        for modes in (False, True):
            points, decisions = predict(draws, orders, modes)
            outputs[tag + ("_joint" if modes else "")] = {
                "counts": {k: len(v) for k, v in draws.items()},
                "elapsed_s": elapsed,
                "worker_s": work,
                "decisions": decisions,
                "predictions": points,
            }
    bagged, evidence = {}, []
    for name, groups in orders.items():
        points, log = aggregate(samples[name], groups)
        bagged.update(points)
        evidence.extend(log)
    outputs["adaptive_bag"] = {
        **outputs["adaptive_joint"],
        "predictions": bagged,
        "decisions": evidence,
    }
    save(root / "simulation-only.json", outputs)
    print(root.name, jobs, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        export(Path(item))
