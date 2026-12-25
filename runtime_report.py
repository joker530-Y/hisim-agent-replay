"""Post-seal audit and same-window, period, stale-clock and probe ablations."""

import json
import sys
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from blind_trial import digest
from budget_study import truth
from fit4060 import load, phase, samples, save
from prefix_report import verify_roots
from runtime_clock import ratio
from runtime_export import ARMS
from runtime_probe import base
from weighted_study import measures


def target(root, name, waves):
    d = root / name
    plan = load(d / "plan.json")
    folder = d / "gpu"
    if load(folder / "settings.json") != load(
        Path(plan["source"]) / "81920/settings.json"
    ):
        raise ValueError("hardware configuration")
    spans = load(folder / "slices.json")
    if not (
        len(spans) == 2 and 0 < spans[0][0] < spans[0][1] < spans[1][0] < spans[1][1]
    ):
        raise ValueError("unexpected target slices")
    latencies = []
    model = load(Path(plan["source"]) / "feedback.json")
    with (
        (folder / "combined.events").open("rb") as src,
        (folder / "trace.events").open("wb") as dest,
    ):
        for index, (start, end) in enumerate(spans):
            src.seek(start)
            raw = src.read(end - start)
            dest.write(raw)
            lines = raw.decode().splitlines()
            ids = {x["rid"] for x in map(json.loads, lines) if x["event"] == "arrival"}
            probe = d / f"probe-{index}"
            manifest = load(probe / "manifest.json")
            train = {rid for block in manifest["train"] for rid in block}
            test = set(manifest["test"])
            if (
                len(train) != 10
                or len(test) != 4
                or train & test
                or ids & (train | test)
            ):
                raise ValueError("probe contamination")
            state = load(probe / "state.json")
            if state["id"] != index:
                raise ValueError("stale calibration")
            data = []
            for shape, dt in samples(lines, ids):
                nominal = base(model, shape)
                data.append(
                    {
                        "phase": phase(shape),
                        "actual": dt,
                        "fixed": nominal,
                        "runtime": nominal
                        * ratio(state, shape, phase(shape) == "decode"),
                    }
                )
            for role, series in [
                ("holdout", load(probe / "holdout.json")),
                ("target", data),
            ]:
                for kind in ("prefill", "decode"):
                    part = [x for x in series if x["phase"] == kind]
                    for arm in sorted(set(part[0]) - {"phase", "actual"}):
                        latencies.append(
                            {
                                "name": name,
                                "index": index,
                                "role": role,
                                "phase": kind,
                                "arm": arm,
                                "steps": len(part),
                                "mean_ms": 1000 * mean(x["actual"] for x in part),
                                "mae_ms": 1000
                                * mean(abs(x[arm] - x["actual"]) for x in part),
                                "bias_ms": 1000
                                * mean(x[arm] - x["actual"] for x in part),
                            }
                        )
    refs = truth(d, waves, plan["validation"])
    if sum(map(len, refs.values())) != 20:
        raise ValueError("incomplete hardware labels")
    counts = verify_roots(folder, plan["validation"], waves)
    return refs, counts, latencies


def cohort(i):
    return 1 if i <= 3 else 2 if i <= 6 else 3


def summarize(rows):
    return {
        **{
            key: mean(r[key] for r in rows)
            for key in (
                "mae",
                "coverage",
                "volatile_coverage",
                "volatile_mae",
                "width",
                "interval_score",
                "passed",
                "strict_pass",
                "elapsed_s",
                "saved_pct",
            )
        },
        "n": len(rows),
        "strict_count": sum(r["strict_pass"] for r in rows),
        "mae_range": [min(r["mae"] for r in rows), max(r["mae"] for r in rows)],
        "v_hits": sum(r["v_hits"] for r in rows),
        "v_n": sum(r["volatile_n"] for r in rows),
    }


def report(root):
    timeline = load(root / "protocol.json")["schedule"]
    seals = load(root / "sealed.json")
    if any(f"{name}/predicted.json" not in seals for name in timeline) or any(
        digest(root / key) != value for key, value in seals.items()
    ):
        raise ValueError("bad prediction seal")
    latency = []
    probes = []
    all_rows = []
    details = []
    results = {}
    hardware = {}
    for tag in ("short", "long"):
        names = [name for name in timeline if name.endswith(tag)]
        if len(names) != 10:
            raise ValueError("unexpected timeline")
        spec = load(root / f"{tag}-spec.json")
        cfg = load(root / f"{tag}.json")
        keys = cfg["volatile"]
        labels = {}
        estimates = {}
        for i, name in enumerate(names, 1):
            d = root / name
            plan = load(d / "plan.json")
            if i != plan["round"] or plan["tag"] != tag:
                raise ValueError("sequence mismatch")
            labels[i], hardware[name], rows = target(root, name, spec)
            latency.extend(rows)
            estimates[i] = load(d / "predicted.json")
            for j in (0, 1):
                p = d / f"probe-{j}"
                state = load(p / "state.json")
                m = load(p / "manifest.json")
                probes.append(
                    {
                        "name": name,
                        "index": j,
                        "epoch_s": m["wall_s"],
                        "seconds": m["elapsed"],
                        "training_s": m["training_s"],
                        **load(p / "sensors.json"),
                        "gate": state["gate"],
                        **{f"prefill{k}": v for k, v in enumerate(state["prefill"])},
                        **{f"decode{k}": v for k, v in enumerate(state["decode"], 1)},
                    }
                )
        save(root / f"{tag}-labels.json", labels)
        for i, pred in estimates.items():
            periods = {
                "matched": labels[i],
                "block": {
                    t: v
                    for j, y in labels.items()
                    if cohort(j) == cohort(i)
                    for t, v in y.items()
                },
                "all": {t: v for y in labels.values() for t, v in y.items()},
            }
            for period, truths in periods.items():
                for arm in ARMS:
                    stats, rows = measures(
                        pred["outputs"][arm], truths, {"volatile": keys}
                    )
                    elapsed = pred["timing"][
                        "static_s" if arm == "static" else "elapsed_s"
                    ]
                    record = {
                        "tag": tag,
                        "round": i,
                        "block": cohort(i),
                        "period": period,
                        "arm": arm,
                        "first_seed": load(root / names[i - 1] / "plan.json")[
                            "workers"
                        ][0],
                        "elapsed_s": elapsed,
                        "saved_pct": 100 * (1 - elapsed / cfg["fixed12"]),
                        "v_hits": sum(r["inside"] for r in rows if r["key"] in keys),
                        **stats,
                    }
                    all_rows.append(record)
                    if period == "matched":
                        details.extend(
                            dict(tag=tag, round=i, arm=arm, **r) for r in rows
                        )
        oracle = {}
        for key in spec:
            ys = [v[key] for y in labels.values() for v in y.values() if key in v]
            oracle[key] = mean(abs(v - median(ys)) for v in ys)
        results[tag] = {
            "fixed12": cfg["fixed12"],
            "volatile": keys,
            "fixed_floor": mean(oracle.values()),
        }
    for tag in ("short", "long", "macro"):
        dest = results.setdefault(tag, {})
        for period in ("matched", "block", "all"):
            dest[period] = {
                arm: summarize(
                    [
                        x
                        for x in all_rows
                        if x["period"] == period
                        and x["arm"] == arm
                        and (tag == "macro" or x["tag"] == tag)
                    ]
                )
                for arm in ARMS
            }
            for arm, m in dest[period].items():
                if period == "matched" or arm == "dynamic":
                    print(
                        tag,
                        period,
                        arm,
                        *[
                            round(m[k], 5)
                            for k in (
                                "mae",
                                "coverage",
                                "volatile_coverage",
                                "strict_pass",
                                "width",
                                "interval_score",
                                "saved_pct",
                            )
                        ],
                        flush=True,
                    )
    results["hardware"] = hardware
    results["step_mae_ms"] = {}
    for row in latency:
        key = "/".join(row[k] for k in ("role", "phase", "arm"))
        results["step_mae_ms"].setdefault(key, []).append(row["mae_ms"])
    results["step_mae_ms"] = {k: mean(v) for k, v in results["step_mae_ms"].items()}
    csv_write(root / "windows.csv", all_rows)
    csv_write(root / "waves.csv", details)
    csv_write(root / "probes.csv", probes)
    csv_write(root / "step-errors.csv", latency)
    save(root / "summary.json", results)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
