"""Exact nested resampling and scoring against three held-out GPU repeats."""

import sys
from functools import cache
from itertools import combinations, permutations
from pathlib import Path
from statistics import mean

from adaptive import allocate, forecast
from adaptive_bag import aggregate
from blind_report import csv_write
from budget_predict import specs_for, timing
from budget_study import distribution, score, truth
from fit4060 import load, save


def archive(folder):
    data = {int(k): v for k, v in load(folder / "trajectories.json").items()}
    if set(data) != set(range(1, 13)):
        raise ValueError("expected twelve draws")
    return data


def resample(data, orders, ref, out):
    """All unordered pilot triples followed by two ordered extra draws."""
    ids = tuple(sorted(data))
    split = {
        k: {
            i: {key: y for key, y in row["rates"].items() if key.startswith(k + "-")}
            for i, row in data.items()
        }
        for k in orders
    }
    if set(orders) != {"A", "B"} or any(
        len(x) != len(orders[k]) for k, d in split.items() for x in d.values()
    ):
        raise ValueError("incomplete trajectory")

    @cache
    def arm(k, subset, method):
        samples = [split[k][i] for i in subset]
        if method == "_bag":
            return aggregate(samples, orders[k])[0]
        return forecast(samples, orders[k], method == "_joint")[0]

    @cache
    def measure(a, b, modes):
        preds = arm("A", a, modes) | arm("B", b, modes)
        metrics = score(preds, ref)[0]
        return dict(**metrics, draws=(len(a) + len(b)) / 2)

    results = {}

    def add(name, a, b):
        for flag in ("", "_joint", "_bag"):
            tag = name + flag
            results.setdefault(tag, []).append(
                measure(tuple(sorted(a)), tuple(sorted(b)), flag)
            )

    dispatch = {}
    designs = []
    for base in combinations(ids, 3):
        pilot = {k: [d[i] for i in base] for k, d in split.items()}
        jobs = allocate(pilot)
        key = "".join(jobs) or "stop"
        dispatch[key] = dispatch.get(key, 0) + 1
        for x, y in permutations([i for i in ids if i not in base], 2):
            extra = (x, y)
            full = base + extra
            add("fixed3", base, base)
            add("fixed5", full, full)
            add(
                "adaptive",
                base + extra[: jobs.count("A")],
                base + extra[: jobs.count("B")],
            )
            row = {
                "pilot": " ".join(map(str, base)),
                "extra1": x,
                "extra2": y,
                "jobs": key,
                "draws": results["adaptive"][-1]["draws"],
            }
            for name, items in results.items():
                row.update(
                    {name + "_" + k: items[-1][k] for k in ("mae", "covered", "passed")}
                )
            designs.append(row)
    if len(ids) == 12:
        add("fixed12", ids, ids)
    csv_write(out.with_suffix(".csv"), designs)
    baseline = results["fixed5"]
    stats = {}
    for name, items in results.items():
        stats[name] = dict(**distribution(items), draws=mean(r["draws"] for r in items))
        if len(items) == len(baseline):
            stats[name].update(
                gained=sum(
                    x["passed"] and not y["passed"]
                    for x, y in zip(items, baseline, strict=True)
                ),
                lost=sum(
                    y["passed"] and not x["passed"]
                    for x, y in zip(items, baseline, strict=True)
                ),
            )
        print(
            out.name,
            name,
            *[
                round(stats[name][k], 4)
                for k in (
                    "draws",
                    "mean_mae",
                    "mean_coverage",
                    "pass_rate",
                    "mean_width",
                )
            ],
            flush=True,
        )
    save(out.with_suffix(".json"), {"dispatch": dispatch, "arms": stats})
    return stats


def prospective(root, ref, orders, baseline, variable):
    details, rows, pool = [], [], {}
    for seed in load(root / "seeds.json"):
        folder = root / str(seed)
        exports = load(folder / "simulation-only.json")
        records = load(folder / "records.json")
        for i in (1, 2, 3):
            pool[len(pool) + 1] = {
                "rates": records[f"A{i:02}"]["rates"] | records[f"B{i:02}"]["rates"]
            }
        for name, run in exports.items():
            metrics, waves = score(run["predictions"], ref)
            details.extend(dict(seed=seed, arm=name, **r) for r in waves)
            row = dict(
                seed=seed,
                arm=name,
                **metrics,
                **run["counts"],
                draws=mean(run["counts"].values()),
                elapsed_s=run["elapsed_s"],
                worker_s=run["worker_s"],
                saved_pct=100 * (1 - run["elapsed_s"] / baseline),
            )
            rows.append(row)
            print(
                seed,
                name,
                round(row["mae"], 4),
                row["covered"],
                row["draws"],
                round(row["saved_pct"], 2),
            )
    csv_write(root / "fresh.csv", rows)
    csv_write(root / "fresh-waves.csv", details)
    summary = {}
    for name in exports:
        items = [r for r in rows if r["arm"] == name]
        summary[name] = dict(
            **distribution(items),
            **{
                k: mean(r[k] for r in items)
                for k in ("draws", "elapsed_s", "worker_s", "saved_pct")
            },
        )
        for tag, keys in (
            ("variable", variable),
            (
                "repeat",
                {
                    f"{order}-{j + 1}"
                    for order, groups in orders.items()
                    for j in range(1, len(groups))
                    if groups[j] == groups[j - 1]
                },
            ),
        ):
            subset = [r for r in details if r["arm"] == name and r["key"] in keys]
            if subset:
                summary[name][tag] = {
                    "keys": sorted(keys),
                    "n": len(subset),
                    "covered": sum(r["inside"] for r in subset),
                    "mae": mean(r["error"] for r in subset),
                    "width": mean(r["width"] for r in subset),
                }
    save(root / "fresh.json", {"baseline_s": baseline, "arms": summary})
    if len(pool) >= 5:
        resample(pool, orders, ref, root / "pilot-pool")


def evaluate(root, budget, action):
    plan = load(budget / "plan.json")
    orders = load(Path(plan["source"]) / "manifest.json")["orders"]
    ref = truth(Path(plan["evaluation_root"]), specs_for(plan), plan["validation"])
    if sum(map(len, ref.values())) != 60:
        raise ValueError("expected 60 validation waves")
    old, new = archive(budget / "archive"), archive(budget)
    if action == "history":
        resample(old, orders, ref, root / "archive")
        resample(new, orders, ref, root / "budget")
    elif action == "fresh":
        for seed in load(root / "seeds.json"):
            group = root / str(seed)
            sim = load(group / "plan.json")
            if any(sim[key] != plan[key] for key in ("source", "capacity", "target")):
                raise ValueError("comparison setup mismatch")
            if load(group / "profile.json") != load(budget / "profile.json"):
                raise ValueError("jitter profile mismatch")
        history = [*old.values(), *new.values()]
        variable = {
            k
            for k in history[0]["rates"]
            if len({row["rates"][k] for row in history}) > 1
        }
        baseline = mean(timing(d, 12)["elapsed_s"] for d in (old, new))
        prospective(root, ref, orders, baseline, variable)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
