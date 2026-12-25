"""Final check of selected primary forecasts from the sealed CPU and RPC records."""

import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from blind_trial import digest
from fit4060 import load, save
from matrix_score import verify


def recount(root, stage):
    grid = root / stage
    for name in ("guard", "predictions", "final", "results", "primary"):
        verify(grid / (name + ".sha256"))
    plan = load(grid / "protocol.json")
    guard = load(grid / "guard.json")
    profiles = load(grid / "final.json")
    with (grid / "primary.csv").open() as stream:
        table = {
            (int(row["round"]), row["case"]): row for row in csv.DictReader(stream)
        }
    errors = []
    bad = []
    totals = Counter()
    for rep, tag, p, c in plan["schedule"]:
        ident = f"{tag}-{p}-{c}"
        g = grid / "gpu" / str(rep) / tag / p / str(c)
        pred = guard[ident]
        point = actual = total = 0
        for i, wave in enumerate(profiles[ident]):
            for r, f in zip(
                load(g / "A1" / f"{i}-gpu.json")["rows"], wave["rows"], strict=True
            ):
                if r["digest"] != f["digest"]:
                    raise ValueError("input")
                estimate = f["pred"][pred["arm"]]
                point += estimate
                actual += r["hits"]
                total += r["prompt"]
                totals["requests"] += 1
                if estimate != r["hits"]:
                    bad.append(
                        {
                            "round": rep,
                            "case": ident,
                            "wave": i + 1,
                            "session": r["session"],
                            "turn": r["turn"],
                            "true": r["hits"],
                            "estimate": estimate,
                            "delta": estimate - r["hits"],
                        }
                    )
        value = abs(100 * actual / total - 100 * point / total)
        if (
            point != pred["point"]
            or abs(value - float(table[rep, ident]["error_pp"])) > 1e-10
        ):
            raise ValueError("primary mismatch")
        errors.append(value)
        totals["inputs"] += total
    result = {
        "comparisons": len(errors),
        "mae": mean(errors),
        "max": max(errors),
        "passed": sum(x <= 0.8 for x in errors),
        **totals,
        "mismatch_count": len(bad),
    }
    print(stage, result)
    save(grid / "primary-audit.json", {**result, "differences": bad})
    paths = [
        grid / "primary-audit.json",
        grid / "primary.sha256",
        Path(__file__).resolve(),
    ]
    (grid / "audit.sha256").write_text("".join(f"{digest(f)}  {f}\n" for f in paths))


if __name__ == "__main__":
    for stage in ("dev", "blind"):
        recount(Path(sys.argv[1]).resolve(), stage)
