"""Score frozen CPU predictions after capture; never use labels for dispatch."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from blind_trial import check, digest
from budget_predict import specs_for
from budget_study import score, truth
from fit4060 import load, save
from weighted_export import volatile
from weighted_modes import TARGET


def measures(predictions, ref, groups):
    stats, rows = score(predictions, ref)
    stats["passed"] = stats["mae"] < TARGET and stats["coverage"] >= 0.90
    for name, keys in groups.items():
        subset = [r for r in rows if r["key"] in keys]
        stats[name + "_n"] = len(subset)
        for metric, col in [
            ("coverage", "inside"),
            ("mae", "error"),
            ("width", "width"),
        ]:
            stats[name + "_" + metric] = (
                mean(r[col] for r in subset) if subset else None
            )
    v = stats["volatile_coverage"]
    stats["strict_pass"] = stats["passed"] and v >= 0.90 if v is not None else None
    return stats, rows


def load_locked(root):
    check(root)
    plan = load(root / "plan.json")
    sealed = load(root / "sealed.json")
    expected = {f"{s}/cpu-only.json" for s in plan["seeds"]} | {
        "reference.json",
        "freeze.json",
    }
    if set(sealed) != expected or any(digest(root / n) != h for n, h in sealed.items()):
        raise ValueError("predictions not sealed")
    if not (root / "gpu-success").exists() or load(root / "gpu/settings.json") != load(
        root / "81920/settings.json"
    ):
        raise ValueError("hardware not ready")
    ref = truth(root, specs_for(plan), plan["validation"])
    by_order = {
        k: [values for trial, values in ref.items() if trial[0] == k]
        for k in ("A", "B")
    }
    if [len(v) for v in by_order.values()] != [3, 3] or sum(
        map(len, ref.values())
    ) != 60:
        raise ValueError("incomplete GPU repeats")
    base = load(root / "reference.json")
    if base["volatile"] != volatile(base["draws"]):
        raise ValueError("changed volatile keys")
    groups = {
        "volatile": base["volatile"],
        "wide": base["wide"],
        "hardware": volatile(by_order),
        "hot": ["A-10", "B-10"],
    }
    return plan, base, ref, groups


def summarize(rows):
    result = {}
    for k in rows[0]:
        if k in ("seed", "arm"):
            continue
        result[k] = mean(r[k] for r in rows) if rows[0][k] is not None else None
    result["groups"] = len(rows)
    result["passed_count"] = sum(r["passed"] for r in rows)
    result["range_mae"] = [min(r["mae"] for r in rows), max(r["mae"] for r in rows)]
    return result


def report(root):
    plan, base, ref, groups = load_locked(root)
    outcomes = defaultdict(list)
    for rates in ref.values():
        for key, y in rates.items():
            outcomes[key].append(y)
    floor = mean(abs(x - median(v)) for v in outcomes.values() for x in v)
    records = []
    details = []
    for seed in plan["seeds"]:
        run = load(root / str(seed) / "cpu-only.json")
        for stage in ("pilot", "actual"):
            elapsed = run["elapsed_s" if stage == "actual" else "pilot_s"]
            counts = run["counts"] if stage == "actual" else {"A": 3, "B": 3}
            for method, output in run[stage].items():
                arm = stage + "_" + method
                stats, rows = measures(output["predictions"], ref, groups)
                records.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        **counts,
                        draws=mean(counts.values()),
                        elapsed_s=elapsed,
                        saved_pct=100 * (1 - elapsed / base["elapsed_s"]),
                        rolling_saved_pct=100 * (1 - elapsed / base["rolling_s"]),
                        **stats,
                    )
                )
                details.extend(dict(seed=seed, arm=arm, **r) for r in rows)
    csv_write(root / "seed-results.csv", records)
    csv_write(root / "wave-results.csv", details)
    arms = {
        name: summarize([r for r in records if r["arm"] == name])
        for name in sorted({r["arm"] for r in records})
    }
    fixed = {
        name: measures(o["predictions"], ref, groups)[0]
        for name, o in base["outputs"].items()
    }
    save(
        root / "summary.json",
        {
            "arms": arms,
            "fixed12": fixed,
            "baseline_s": base["elapsed_s"],
            "rolling_s": base["rolling_s"],
            "floor": floor,
            "outcomes": outcomes,
            "subsets": groups,
        },
    )
    for arm, x in arms.items():
        print(
            arm,
            *(
                round(x[k], 5) if x[k] is not None else None
                for k in [
                    "draws",
                    "mae",
                    "coverage",
                    "volatile_coverage",
                    "passed",
                    "strict_pass",
                    "saved_pct",
                ]
            ),
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
