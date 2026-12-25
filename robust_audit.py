"""Independent recount from the raw responses, with timeline evidence for misses."""

import csv
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean

from align_eviction import first, streams
from blind_report import csv_write, trace_windows
from blind_trial import digest
from fit4060 import load, save
from matrix_diagnostics import selected
from matrix_score import verify


def preceding(root, summary):
    """Compare the pre-hot batch across all repeats of the worst cell."""
    _, tag, policy, cap = summary["overall"]["worst"][0]
    history = {}
    for rep in (1, 2, 3):
        d = root / f"r{rep}-{tag}" / policy / str(cap)
        sides = []
        for k in ("gpu", "sim"):
            (events,) = trace_windows(d, k, ["A1"])
            sides.append(streams(events, load(d / "A1" / f"2-{k}.json")["rows"]))
        gpu, sim = sides
        history[rep] = {
            name: first(gpu[name], sim[name], position=name == "arrival")
            for name in ("arrival", "step", "evict", "lock", "match")
        }
    save(root / "preceding-wave.json", history)


def recount(root):
    verify(root / "results.sha256")
    with (root / "cells.csv").open() as f:
        cells = {
            (int(x["round"]), x["load"], x["policy"], int(x["cap"])): x
            for x in csv.DictReader(f)
        }
    errors = []
    gpu_rates = {}
    all_cases = []
    counts = []
    for rep, tag, p, c in load(root / "protocol.json")["schedule"]:
        k = (rep, tag, p, c)
        cell = cells[k]
        d = root / f"r{rep}-{tag}" / p / str(c)
        verify(d / "complete.sha256")
        hits = {"gpu": 0, "sim": 0}
        total = 0
        segments = {}
        for j in range(4):
            pair = {eng: load(d / "A1" / f"{j}-{eng}.json")["rows"] for eng in hits}
            differing = []
            for g, s in zip(pair["gpu"], pair["sim"], strict=True):
                if any(
                    g[field] != s[field]
                    for field in [
                        "session",
                        "turn",
                        "prompt",
                        "output",
                        "gap",
                        "digest",
                        "priority",
                    ]
                ):
                    raise ValueError("unpaired")
                total += g["prompt"]
                hits["gpu"] += g["hits"]
                hits["sim"] += s["hits"]
                if g["hits"] != s["hits"]:
                    differing.append((g, s))
            if not differing:
                continue
            if not segments:
                for engine in hits:
                    (segments[engine],) = trace_windows(d, engine, ["A1"])
            gpu, sim = (streams(segments[eng], pair[eng]) for eng in hits)
            diffs = {
                kind: first(gpu[kind], sim[kind], position=kind == "arrival")
                for kind in ("arrival", "step", "evict", "match", "lock", "touch")
            }
            cases = []
            for g, s in differing:
                cases.append(
                    {
                        "session": g["session"],
                        "turn": g["turn"],
                        "delta": s["hits"] - g["hits"],
                        "gpu": selected(segments["gpu"], g["rid"]),
                        "sim": selected(segments["sim"], s["rid"]),
                    }
                )
            all_cases.append(
                {
                    "round": rep,
                    "load": tag,
                    "policy": p,
                    "cap": c,
                    "wave": j + 1,
                    "first": diffs,
                    "requests": cases,
                }
            )
        if int(cell["total"]) != total or any(
            int(cell[eng + "_hits"]) != hits[eng] for eng in hits
        ):
            raise ValueError("counts")
        errors.append(Fraction(100 * abs(hits["gpu"] - hits["sim"]), total))
        gpu_rates[k] = Fraction(100 * hits["gpu"], total)
        counts.append(
            {
                "round": rep,
                "load": tag,
                "policy": p,
                "cap": c,
                "prompt": total,
                **hits,
                "error_pp": float(errors[-1]),
            }
        )
    pairs = []
    for rep, tag, p, c in cells:
        if rep == 1:
            for i, j in combinations([1, 2, 3], 2):
                pairs.append(abs(gpu_rates[i, tag, p, c] - gpu_rates[j, tag, p, c]))
    summary = load(root / "summary.json")
    if (
        len(errors) != 72
        or len(pairs) != 72
        or sum(len(v["requests"]) for v in all_cases)
        != summary["overall"]["mismatches"]
    ):
        raise ValueError("coverage")
    for x, y in [
        (mean(errors), summary["overall"]["mean_pp"]),
        (max(errors), summary["overall"]["worst_pp"]),
        (mean(pairs), summary["gpu_variation"]["avg_gpu_pair_pp"]),
    ]:
        if abs(float(x) - y) > 1e-11:
            raise ValueError("disagreement")
    csv_write(root / "recount.csv", counts)
    save(root / "events-audit.json", all_cases)
    preceding(root, summary)
    files = [
        Path(__file__).resolve(),
        root / "results.sha256",
        root / "recount.csv",
        root / "events-audit.json",
        root / "preceding-wave.json",
    ]
    (root / "audit.sha256").write_text("".join(f"{digest(f)}  {f}\n" for f in files))
    print(
        "Verified: 72 raw pairs, mean, max, GPU pairwise mean",
        float(mean(errors)),
        float(max(errors)),
        float(mean(pairs)),
    )


if __name__ == "__main__":
    recount(Path(sys.argv[1]))
