"""Nested-budget ablation. Only the scoring pass reads target GPU responses."""

import sys
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from budget_predict import load_simulations, predict, read_rates, specs_for, timing
from fit4060 import load, save
from risk_report import interval_stats, verify

BUDGETS = (3, 5, 12)


def truth(root, waves, validation):
    if verify(root / "gpu", waves) != validation:
        raise ValueError("wrong validation runs")
    return {trial: read_rates(root / "gpu", trial, waves)[0] for trial in validation}


def score(predictions, ref, level=0.9):
    rows = []
    for trial, rates in ref.items():
        for key, y in rates.items():
            p = predictions[key]
            inside, width, loss = interval_stats(y, p["lower"], p["upper"], level)
            rows.append(
                dict(
                    trial=trial,
                    key=key,
                    actual=y,
                    **p,
                    error=abs(y - p["point"]),
                    inside=inside,
                    width=width,
                    interval_score=loss,
                )
            )
    errors = [r["error"] for r in rows]
    covered = sum(r["inside"] for r in rows)
    result = {
        "mae": sum(errors) / len(rows),
        "covered": covered,
        "coverage": covered / len(rows),
        "width": sum(r["width"] for r in rows) / len(rows),
        "interval_score": sum(r["interval_score"] for r in rows) / len(rows),
        "worst": max(errors),
        "p95": sorted(errors)[ceil(0.95 * len(rows)) - 1],
        "passed": sum(errors) / len(rows) < 1 and covered >= level * len(rows),
    }
    return result, rows


def distribution(items):
    return {
        "count": len(items),
        "passed": sum(r["passed"] for r in items),
        "pass_rate": mean(r["passed"] for r in items),
        "pass_mae": mean(r["mae"] < 1 for r in items),
        "pass_coverage": mean(r["coverage"] >= 0.90 for r in items),
        "mean_mae": mean(r["mae"] for r in items),
        "mean_coverage": mean(r["coverage"] for r in items),
        "mean_width": mean(r["width"] for r in items),
        "mean_interval_score": mean(r["interval_score"] for r in items),
        "range_mae": [min(r["mae"] for r in items), max(r["mae"] for r in items)],
        "range_covered": [
            min(r["covered"] for r in items),
            max(r["covered"] for r in items),
        ],
    }


def evaluate(source, dest):
    plan = load(source / "plan.json")
    if plan["draws"] != 12:
        raise ValueError("12 trajectories required")
    waves = specs_for(plan)
    draws = load_simulations(source, waves)
    horizon = {n: predict(draws, range(1, n + 1)) for n in BUDGETS}
    save(dest / "predictions.json", horizon)
    save(dest / "trajectories.json", draws)
    ref = truth(Path(plan.get("evaluation_root", source)), waves, plan["validation"])
    varied = {k for k, v in horizon[12].items() if v["upper"] > v["lower"]}
    by_budget = {}
    samples = []
    detail = []
    for n in BUDGETS:
        primary, rows = score(horizon[n], ref)
        for r in rows:
            detail.append(dict(budget=n, **r))
        primary.update(timing(draws, n))
        primary["saved_pct"] = 100 * (
            1 - primary["elapsed_s"] / timing(draws, 12)["elapsed_s"]
        )
        primary["repeats"] = {
            trial: score(horizon[n], {trial: y})[0] for trial, y in ref.items()
        }
        for name, subset in [
            ("variable", [r for r in rows if r["key"] in varied]),
            ("nonzero", [r for r in rows if r["width"] > 0]),
            ("hot", [r for r in rows if r["key"].endswith("-10")]),
        ]:
            primary[name] = {
                "n": len(subset),
                "covered": sum(r["inside"] for r in subset),
                "mae": mean(r["error"] for r in subset) if subset else None,
            }
        group = []
        for ids in combinations(range(1, 13), n):
            measures, _ = score(predict(draws, ids), ref)
            group.append(dict(n=n, ids=" ".join(map(str, ids)), **measures))
        samples.extend(group)
        by_budget[n] = {"primary": primary, "subsets": distribution(group)}
        print(
            n,
            round(primary["mae"], 4),
            primary["covered"],
            round(primary["width"], 4),
            round(primary["elapsed_s"], 1),
            by_budget[n]["subsets"]["passed"],
            len(group),
        )
    csv_write(dest / "subsets.csv", samples)
    csv_write(dest / "waves.csv", detail)
    save(dest / "summary.json", by_budget)
    return by_budget


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) > 2:
        dest = Path(sys.argv[2])
        dest.mkdir(exist_ok=True)
    else:
        dest = root
    evaluate(root, dest)
