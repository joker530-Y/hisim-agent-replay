"""Use the original forecast where the entire modeled spread fits the error budget."""

import csv
import sys
from pathlib import Path

from blind_report import csv_write
from blind_trial import digest
from branch_score import stats
from fit4060 import load, save
from matrix_score import verify

LIMIT = 0.8


def decide(waves):
    totals = sum(w["input"] for w in waves)
    width = sum(
        max(r["hits"].values()) - min(r["hits"].values())
        for w in waves
        for r in w["rows"]
    )
    arm = "baseline" if 100 * width <= LIMIT * totals else "refined"
    return {
        "arm": arm,
        "spread_bound_pp": 100 * width / totals,
        "point": sum(w["totals"][arm] for w in waves),
    }


def seal(grid):
    verify(grid / "final.sha256")
    points = {k: decide(v) for k, v in load(grid / "final.json").items()}
    save(grid / "guard.json", points)
    files = [grid / "guard.json", grid / "final.sha256", Path("branch_guard.py")]
    (grid / "guard.sha256").write_text("".join(f"{digest(f)}  {f}\n" for f in files))
    print(
        "sealed",
        len(points),
        "CPU predictions",
        digest(grid / "guard.json"),
        flush=True,
    )


def evaluate(grid):
    verify(grid / "guard.sha256")
    verify(grid / "results.sha256")
    guard = load(grid / "guard.json")
    pairs = []
    with (grid / "arms.csv").open() as f:
        for row in csv.DictReader(f):
            entry = guard[row["case"]]
            if row["arm"] != entry["arm"]:
                continue
            for k in ("round", "cap", "input", "gpu_hits"):
                row[k] = int(row[k])
            for k in (
                "error_pp",
                "signed_pp",
                "request_abs_pp",
                "point_pct",
                "actual_pct",
                "predicted_hits",
            ):
                row[k] = float(row[k])
            if row["predicted_hits"] != entry["point"]:
                raise ValueError("prediction changed")
            row["spread_bound_pp"] = entry["spread_bound_pp"]
            pairs.append(row)
    if len(pairs) != (30 if grid.name == "dev" else 72):
        raise ValueError("missing pairs")
    result = {"overall": stats(pairs)}
    for k in ["round", "tag", "cap", "case"]:
        result[k] = {
            v: stats([r for r in pairs if r[k] == v])
            for v in sorted({r[k] for r in pairs})
        }
    result["worst"] = [
        (r["case"], r["round"])
        for r in pairs
        if r["error_pp"] == result["overall"]["worst_pp"]
    ]
    result["case_all_pass"] = sum(
        x["worst_pp"] <= LIMIT for x in result["case"].values()
    )
    result["mean_simulations"] = (
        len(load(grid / "simulated.json")) + len(load(grid / "refined.json"))
    ) / len(guard)
    save(grid / "primary.json", result)
    csv_write(grid / "primary.csv", pairs)
    files = [
        grid / n
        for n in (
            "primary.json",
            "primary.csv",
            "results.sha256",
            "guard.sha256",
            "recount.json",
        )
    ]
    (grid / "primary.sha256").write_text("".join(f"{digest(f)}  {f}\n" for f in files))
    print(grid.name, result["overall"])


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    {"predict": seal, "score": evaluate}[sys.argv[2]](folder)
