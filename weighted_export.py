"""Audit CPU replay; lock all point/interval ablations before RTX scoring."""

import sys
from pathlib import Path
from statistics import mean

import adaptive
from adaptive_worker import pilot_samples
from blind_trial import check, digest
from budget_predict import read_rates, specs_for, trace_times
from fit4060 import load, save
from risk_report import verify
from weighted_modes import forecast, schedule, uncertainty

METHODS = ("median", "joint", "weighted", "calibrated", "weighted_l1")


def variant(rows, groups, mode, margin):
    if mode in ("median", "joint"):
        return adaptive.forecast(rows, groups, mode == "joint")
    if mode not in METHODS:
        raise ValueError(mode)
    out, log = forecast(rows, groups, 0 if mode == "weighted" else margin)
    if mode == "weighted_l1":
        # Secondary L1 decision. At exact ties use the midpoint of minimizers.
        for item in log:
            for j, k in enumerate(item["keys"]):
                ordered = sorted((v[j], p) for _, v, p in item["states"])
                cumulative = 0
                for i, (value, p) in enumerate(ordered):
                    cumulative += p
                    if cumulative >= 0.5 - 1e-12:
                        out[k]["point"] = (
                            (value + ordered[i + 1][0]) / 2
                            if abs(cumulative - 0.5) < 1e-12
                            else value
                        )
                        break
    return out, log


def compare(draws, orders, margin):
    variants = {}
    for mode in METHODS:
        preds = {}
        logs = []
        for k, groups in orders.items():
            out, log = variant(draws[k], groups, mode, margin)
            preds.update(out)
            logs.extend(log)
        variants[mode] = {"predictions": preds, "decisions": logs}
    return variants


def elapsed(rows):
    return max(x["end"] for x in rows) - min(x["start"] for x in rows)


def capture(folder, waves, settings, orders, margin):
    config = load(folder / "plan.json")
    workers = config["workers"]
    if workers != list(range(int(folder.name), int(folder.name) + 3)):
        raise ValueError("seed group mismatch")
    pilot = pilot_samples(folder, config, waves)
    jobs = schedule(pilot)
    draws = {k: list(v) for k, v in pilot.items()}
    traces = {}
    for i, w in enumerate(workers):
        d = folder / str(w)
        log = (d / "server.log").read_text()
        if (
            load(d / "settings.json") != settings
            or f"Block jitter enabled {w}" not in log
            or "RTX4060 step model active True" not in log
        ):
            raise ValueError("model or capacity mismatch")
        trials = verify(d, waves)
        expected = [f"{k}{i + 1:02}" for k in ("AB" if i % 2 == 0 else "BA")]
        if trials != expected + jobs[i : i + 1] or load(d / "dispatch.json") != jobs:
            raise ValueError("dispatch mismatch")
        times = trace_times(d / "trace.events", trials)
        for t in trials:
            rates, work = read_rates(d, t, waves)
            start, end = times[t]
            traces[t] = {
                "worker": w,
                "rates": rates,
                "start": start,
                "end": end,
                "work": work,
            }
            if t in jobs:
                draws[t[0]].append(rates)
    base = [v for t, v in traces.items() if t not in jobs]
    records = {
        "jobs": jobs,
        "workers": workers,
        "traces": traces,
        "uncertainty": {k: uncertainty(v) for k, v in pilot.items()},
        "counts": {k: len(v) for k, v in draws.items()},
        "pilot_s": elapsed(base),
        "elapsed_s": elapsed(list(traces.values())),
        "worker_s": sum(r["work"] for r in traces.values()),
        "pilot": compare(pilot, orders, margin),
        "actual": compare(draws, orders, margin),
    }
    save(folder / "cpu-only.json", records)
    print(folder.name, jobs, round(records["elapsed_s"], 2), flush=True)
    return records


def volatile(draws, cutoff=0):
    spans = {}
    for rows in draws.values():
        for key in rows[0]:
            values = [r[key] for r in rows]
            spans[key] = max(values) - min(values)
    return sorted(k for k, v in spans.items() if v > cutoff)


def lock(root):
    check(root)
    plan = load(root / "plan.json")
    seeds = plan["seeds"]
    if len(seeds) != 10 or len({k + i for k in seeds for i in range(3)}) != 30:
        raise ValueError("need ten independent seed groups")
    waves = specs_for(plan)
    orders = load(root / "manifest.json")["orders"]
    settings = load(root / "81920/settings.json")
    margin = load(root / "transfer.json")["margin"]
    captures = []
    for s in seeds:
        folder = root / str(s)
        if not (folder / "success").exists():
            raise RuntimeError("incomplete simulation")
        captures.append(capture(folder, waves, settings, orders, margin))
    reference = {
        k: [c["traces"][f"{k}{i:02}"]["rates"] for c in captures[:4] for i in (1, 2, 3)]
        for k in orders
    }
    spans = [
        sum(c["pilot_s"] for c in captures[i : i + 4]) for i in range(len(captures) - 3)
    ]
    save(
        root / "reference.json",
        {
            "draws": reference,
            "volatile": volatile(reference),
            "wide": volatile(reference, 2),
            "elapsed_s": spans[0],
            "rolling_s": mean(spans),
            "outputs": compare(reference, orders, margin),
        },
    )
    outputs = [root / str(k) / "cpu-only.json" for k in seeds] + [
        root / "reference.json",
        root / "freeze.json",
    ]
    save(root / "sealed.json", {str(p.relative_to(root)): digest(p) for p in outputs})
    print("predictions locked", digest(root / "sealed.json"), flush=True)


if __name__ == "__main__":
    lock(Path(sys.argv[1]))
