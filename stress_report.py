"""Rebuild paired results against the frozen corpus and export a per-turn audit."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from fetch_weka import REV
from stress import IDS, compare, count, prepare, validate


def read(path):
    return json.loads(path.read_bytes())


def audit(directory, plans):
    root = directory / "test"
    cfg = read(root / "config.json")
    if cfg["weka"] != REV or cfg["ids"] != IDS or cfg["namespace"] != "isolated":
        raise ValueError("unexpected corpus or namespace")
    results = read(root / "results.json")
    if "levels" in cfg:
        planned = {
            (n, rep) for n in cfg["levels"] for rep in range(1, cfg["repeats"] + 1)
        }
        if {(r["level"], r["rep"]) for r in results} != planned:
            raise ValueError("incomplete trial matrix")
    seen = set()
    for r in results:
        n = r["level"]
        key = (n, r["rep"])
        if key in seen:
            raise ValueError("duplicate trial")
        seen.add(key)
        expected = [e for plan in plans[:n] for e, _ in plan]
        pair = []
        for backend in ["sim", "gpu"]:
            data = read(root / f"{r['rep']}-{n}-{backend}.json")
            for spec, row in zip(expected, data["rows"], strict=True):
                if not all(row[k] == value for k, value in spec.items()):
                    raise ValueError((backend, key, "source mismatch"))
                if row["turn"] == 1 and row["hits"] != 0:
                    raise ValueError("cold independent prefixes expected")
            if validate(data["rows"]) != n or data["peak"] != n:
                raise ValueError("peak")
            delta = (
                count(data["after"]) - count(data["before"]) if data["after"] else None
            )
            if data["evicted"] != delta or (delta is not None and delta < 0):
                raise ValueError("eviction counter")
            pair.append(data)
        if r != dict(rep=r["rep"], level=n, **compare(*pair)):
            raise ValueError("results do not match request logs")
        for a, b in zip(pair[0]["rows"], pair[1]["rows"], strict=True):
            yield {
                "capacity": cfg["capacity"],
                "level": n,
                "rep": r["rep"],
                "session": a["session"],
                "turn": a["turn"],
                "prompt": a["prompt"],
                "output": a["output"],
                "body_sha256": a["digest"],
                "sim_hits": a["hits"],
                "gpu_hits": b["hits"],
                "diff": a["hits"] - b["hits"],
                "sim_start": a["start"],
                "gpu_start": b["start"],
                "sim_end": a["end"],
                "gpu_end": b["end"],
                "sim_retractions": a["retractions"],
                "gpu_retractions": b["retractions"],
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directories", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    plans = [prepare(key, i) for i, key in enumerate(IDS)]
    rows = []
    for d in args.directories:
        rows.extend(audit(d, plans))
        results = read(d / "test/results.json")
        for level in sorted({r["level"] for r in results}):
            sub = [r for r in results if r["level"] == level]
            print(
                d.name,
                level,
                len(sub),
                {
                    k: round(mean(r[k] for r in sub), 5)
                    for k in (
                        "sim_pct",
                        "gpu_pct",
                        "error_pp",
                        "weighted_request_error_pp",
                    )
                },
            )
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Verified pairs:",
        len(rows),
        "different hits:",
        sum(r["diff"] != 0 for r in rows),
    )


if __name__ == "__main__":
    main()
