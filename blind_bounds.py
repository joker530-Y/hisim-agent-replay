"""Post-hoc pairwise lower bounds for the worst repeat of any fixed prediction."""

import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

from align_eviction import first, streams
from blind_report import CAPS, load, save, trace_windows


def bounds(rows):
    records = []
    for order in ("A", "B"):
        for cap in [*CAPS, "all"]:
            trials = {
                rep: {
                    (r["cap"], r["wave"]): r["gpu_pct"]
                    for r in rows
                    if r["order"] == order
                    and r["rep"] == rep
                    and (r["cap"] == cap or cap == "all")
                }
                for rep in [1, 2, 3]
            }
            for i, j in combinations(trials, 2):
                a, b = trials[i], trials[j]
                if a.keys() != b.keys() or len(a) != (30 if cap == "all" else 10):
                    raise ValueError("unpaired wave")
                distance = mean(abs(a[k] - b[k]) for k in a)
                records.append(
                    {
                        "cap": cap,
                        "left": f"{order}{i}",
                        "right": f"{order}{j}",
                        "gpu_distance_pp": distance,
                        "worst_repeat_bound_pp": distance / 2,
                    }
                )
    return records


def main(p):
    rows = load(p / "results.json")
    worst = max(rows, key=lambda r: r["error_pp"])
    trials = load(p / "manifest.json")["trials"]
    folder = p / str(worst["cap"])
    traces = []
    for key in ["gpu", "sim"]:
        events = next(
            t
            for n, t in zip(trials, trace_windows(folder, key, trials))
            if n == worst["trial"]
        )
        data = load(folder / worst["trial"] / f"{worst['wave'] - 1}-{key}.json")
        traces.append(streams(events, data["rows"]))
    g, s = traces
    save(
        p / "bounds.json",
        {
            "pairwise": bounds(rows),
            "worst": worst,
            "first": {k: first(g[k], s[k], True) for k in g},
            "high_error_fraction": sum(
                r["error_pp"] for r in rows if r["error_pp"] >= 1
            )
            / (sum(r["error_pp"] for r in rows) or 1),
        },
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
