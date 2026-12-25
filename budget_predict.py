"""Prediction and timing use simulated trajectories only, without GPU labels."""

import json
import sys
from pathlib import Path
from statistics import median

from blind_trial import check
from fit4060 import load, save
from holdout import plans
from risk_model import interval, pct
from risk_report import verify


def specs_for(plan):
    source = Path(plan["source"])
    check(source)
    manifest = load(source / "manifest.json")
    prepared = plans(manifest)
    return {
        f"{order}-{idx + 1}": {
            "specs": [s for slot in group for s, _ in prepared[slot]]
        }
        for order, groups in manifest["orders"].items()
        for idx, group in enumerate(groups)
    }


def read_rates(root, trial, waves):
    rates = {}
    work = 0.0
    for j in range(10):
        data = load(root / trial / f"{j}.json")
        key = f"{trial[0]}-{j + 1}"
        for r, s in zip(data["rows"], waves[key]["specs"], strict=True):
            if any(r[k] != v for k, v in s.items()):
                raise ValueError("request mismatch")
        total = sum(r["prompt"] for r in data["rows"])
        rates[key] = pct([r["hits"] for r in data["rows"]], total)
        work += data["elapsed"]
    return rates, work


def trace_times(path, names):
    times = {}
    active = None
    with path.open() as stream:
        it = iter(names)
        for event in map(json.loads, stream):
            if event["event"] == "flush":
                active = next(it)
                times[active] = [event["t"], event["t"]]
            elif active is not None:
                times[active][1] = event["t"]
    if set(times) != set(names):
        raise ValueError("missing flush")
    return times


def load_simulations(out, waves):
    plan = load(out / "plan.json")
    draws = {}
    for worker in plan["workers"]:
        root = out / str(worker)
        settings = load(root / "settings.json")
        if settings["max_total_num_tokens"] != 81920:
            raise ValueError(worker)
        log = (root / "server.log").read_text()
        if (
            f"Block jitter enabled {worker}" not in log
            or "RTX4060 step model active True" not in log
        ):
            raise ValueError("inactive model")
        trials = verify(root, waves)
        times = trace_times(root / "trace.events", trials)
        for trial in trials:
            i = int(trial[1:])
            if plan["workers"][(i - 1) % len(plan["workers"])] != worker:
                raise ValueError(trial)
            row = draws.setdefault(
                i,
                {
                    "worker": worker,
                    "rates": {},
                    "work": 0.0,
                    "start": float("inf"),
                    "end": 0.0,
                },
            )
            rates, work = read_rates(root, trial, waves)
            if set(rates) & set(row["rates"]):
                raise ValueError("duplicate order")
            row["rates"].update(rates)
            row["work"] += work
            row["start"] = min(row["start"], times[trial][0])
            row["end"] = max(row["end"], times[trial][1])
    if set(draws) != set(range(1, plan["draws"] + 1)) or any(
        set(x["rates"]) != set(waves) for x in draws.values()
    ):
        raise ValueError("incomplete simulation matrix")
    return draws


def predict(draws, ids, level=0.9):
    predictions = {}
    for key in draws[ids[0]]["rates"]:
        sample = [draws[i]["rates"][key] for i in ids]
        lo, hi = interval(sample, level)
        predictions[key] = {"point": median(sample), "lower": lo, "upper": hi}
    return predictions


def timing(draws, n):
    chosen = [draws[i] for i in range(1, n + 1)]
    return {
        "elapsed_s": max(x["end"] for x in chosen) - min(x["start"] for x in chosen),
        "worker_s": sum(x["work"] for x in chosen),
    }


def export(out):
    plan = load(out / "plan.json")
    waves = specs_for(plan)
    draws = load_simulations(out, waves)
    save(
        out / "simulation-only.json",
        {
            "timing": timing(draws, len(draws)),
            "predictions": predict(
                draws, list(range(1, len(draws) + 1)), plan["target"]
            ),
        },
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]))
