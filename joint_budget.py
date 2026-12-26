"""Secondary time-budget ablation. Restrict the sequential rule to three or five."""

import sys
from pathlib import Path

from blind_report import csv_write
from blind_trial import digest
from complex_trial import seal
from fit4060 import load
from joint_score import summary
from ordered_trial import verify_files
from tail_score import metrics


def budget(folder, action):
    record = folder / "budget.seal"
    if action == "register":
        if (folder / "gpu").exists():
            raise ValueError("already evaluated")
        seal(
            record,
            {str(p): digest(p) for p in (Path(__file__), folder / "locked.json")},
        )
        print(digest(record))
        return
    if action != "score":
        raise ValueError(action)
    verify_files(load(record))
    verify_files(load(folder / "forecast.seal"))
    pred = load(folder / "predictions.json")
    cells = []
    for tag, policy, cap in load(folder / "protocol.json")["cases"]:
        case = pred[f"{tag}-{policy}-{cap}"]
        source = "joint3" if case["adaptive_n"] == 3 else "joint5"
        cells.append((tag, policy, cap, source))
    import csv

    with (folder / "joint-pairs.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    pairs = []
    for tag, policy, cap, source in cells:
        for row in data:
            if (row["tag"], row["policy"], int(row["cap"]), row["method"]) != (
                tag,
                policy,
                cap,
                source,
            ):
                continue
            triple = [int(row[k]) for k in ("point", "lo", "hi")]
            pairs.append(
                {
                    "tag": tag,
                    "policy": policy,
                    "cap": cap,
                    "rep": int(row["rep"]),
                    "method": "budget",
                    "floor": float(row["floor"]),
                    "samples": int(row["samples"]),
                    "seconds": float(row["seconds"]),
                    "wall": float(row["wall"]),
                    **metrics(triple, int(row["actual"]), int(row["n"])),
                }
            )
    if len(pairs) != len(cells) * 10:
        raise ValueError("incomplete budget control")
    csv_write(folder / "joint-budget.csv", pairs)
    print(summary(pairs))


if __name__ == "__main__":
    budget(Path(sys.argv[1]).resolve(), sys.argv[2])
