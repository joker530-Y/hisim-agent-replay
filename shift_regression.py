"""Summarize blind, historical and generated groups and optionally fail CI."""

import argparse
import csv
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import mean

from verify_shift_results import CODES, MODES, POLICIES, SPLITS, TAGS, verify


def summarize(rows):
    if len(rows) != len(CODES) or {r["seeds"] for r in rows} != set(CODES):
        raise ValueError("missing or duplicate quartets")
    averages = {
        k: mean(float(r[k]) for r in rows)
        for k in (
            "mae",
            "floor",
            "excess",
            "width",
            "interval_score",
            "coverage",
            "samples",
            *POLICIES,
        )
    }
    worst = max(averages[p] for p in POLICIES)
    count = sum(int(r["passed"]) for r in rows)
    return dict(
        averages,
        worst_policy=worst,
        passes=count,
        pass_rate=count / len(rows),
        ok=count >= 63
        and averages["excess"] <= 0.15
        and worst <= 0.30
        and averages["coverage"] >= 0.95
        and averages["samples"] <= 4,
    )


def report(root, mode="transfer", reference="base"):
    with redirect_stdout(StringIO()):
        verify(root)
    all_rows = []
    for name in ("groups", "workloads"):
        with (root / f"shift-{name}.csv").open(newline="") as f:
            all_rows.extend(csv.DictReader(f))
    results = {}
    for group in ("all", *SPLITS, *TAGS):
        rows = [r for r in all_rows if r["group"] == group]
        result, base = [
            summarize([r for r in rows if r["mode"] == m]) for m in (mode, reference)
        ]
        result["delta_excess"] = result["excess"] - base["excess"]
        result["delta_coverage"] = result["coverage"] - base["coverage"]
        result["delta_width"] = result["width"] - base["width"]
        results[group] = result
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", nargs="?", type=Path, default=Path(__file__).parent / "results"
    )
    ap.add_argument("--mode", choices=MODES, default="transfer")
    ap.add_argument("--reference", choices=MODES, default="base")
    ap.add_argument("--gate", nargs="+", choices=["all", *SPLITS, *TAGS])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    data = report(args.root, args.mode, args.reference)
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print(
            "group excess worst_policy coverage width pass/70 delta_excess delta_coverage status"
        )
        for key, r in data.items():
            print(
                key,
                *[
                    round(r[k], 5)
                    for k in (
                        "excess",
                        "worst_policy",
                        "coverage",
                        "width",
                        "passes",
                        "delta_excess",
                        "delta_coverage",
                    )
                ],
                "PASS" if r["ok"] else "FAIL",
            )
    if args.gate and not all(data[k]["ok"] for k in args.gate):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
