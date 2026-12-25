"""Score pooled hit counts per policy/capacity. Report diagnostics separately."""

import argparse
import csv
import hashlib
import itertools
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from audit4060 import audit
from blind_report import csv_write, trace_windows
from blind_trial import CAPS
from fit4060 import load, save
from matrix_trial import POLICIES, settings
from stress import compare, count

STRATEGIES = {
    "lru": "LRUStrategy",
    "slru": "SLRUStrategy",
    "tlru": "TLRUStrategy",
    "priority": "PriorityStrategy",
}


def cell(policy, cap, rows):
    if not rows:
        raise ValueError("empty combination")
    for r in rows:
        if (
            any(type(r[k]) is not int for k in ("total", "sim_hits", "gpu_hits"))
            or r["total"] <= 0
            or any(not 0 <= r[k] <= r["total"] for k in ("sim_hits", "gpu_hits"))
        ):
            raise ValueError("invalid token counts")
    total, sim, gpu = (
        sum(r[k] for r in rows) for k in ("total", "sim_hits", "gpu_hits")
    )
    return {
        "policy": policy,
        "cap": cap,
        "total": total,
        "sim_hits": sim,
        "gpu_hits": gpu,
        "sim_pct": 100 * sim / total,
        "gpu_pct": 100 * gpu / total,
        "signed_pp": 100 * (sim - gpu) / total,
        "error_pp": 100 * abs(sim - gpu) / total,
    }


def aggregate(cells, capacities=CAPS):
    if (
        not capacities
        or len(set(capacities)) != len(capacities)
        or min(capacities) <= 0
    ):
        raise ValueError("expected distinct positive capacities")
    expected = set(itertools.product(STRATEGIES, capacities))
    if (
        len(cells) != len(expected)
        or {(c["policy"], c["cap"]) for c in cells} != expected
    ):
        raise ValueError("missing, duplicated or unexpected policy/capacity")
    worst = max(cells, key=lambda r: r["error_pp"])
    avg = mean(r["error_pp"] for r in cells)
    mx = worst["error_pp"]
    return {
        "mean_pp": avg,
        "worst_pp": mx,
        "worst_combinations": [
            [r["policy"], r["cap"]] for r in cells if r["error_pp"] == mx
        ],
        "per_policy_pp": {
            p: mean(r["error_pp"] for r in cells if r["policy"] == p)
            for p in STRATEGIES
        },
        "per_capacity_pp": {
            c: mean(r["error_pp"] for r in cells if r["cap"] == c) for c in capacities
        },
        "mean_under_1": avg < 1,
        "worst_under_3": mx < 3,
        "target_met": avg < 1 and mx < 3,
        "meets_public_pass_thresholds": avg <= 2 and mx <= 5,
        "meets_public_excellent_and_pass_thresholds": avg <= 1 and mx <= 5,
    }


def score_counts(rows, capacities=CAPS):
    """Score paired counts from other backends. Require the same waves and input sizes."""
    grouped = defaultdict(dict)
    for row in rows:
        key = (row["policy"], int(row["cap"]))
        wave = (row["trial"], int(row["wave"]))
        if not wave[0] or wave[1] <= 0 or wave in grouped[key]:
            raise ValueError(("empty trial or invalid/duplicate wave", key, wave))
        grouped[key][wave] = {k: int(row[k]) for k in ("total", "sim_hits", "gpu_hits")}
    signatures = {
        frozenset((w, r["total"]) for w, r in waves.items())
        for waves in grouped.values()
    }
    if len(signatures) != 1:
        raise ValueError("empty or unpaired trial, wave or prompt counts")
    cells = [cell(p, c, list(waves.values())) for (p, c), waves in grouped.items()]
    return {**aggregate(cells, capacities), "cells": cells}


def verify_choices(events, policy):
    choices = [e for e in events if e["event"] == "choice"]
    evicted = [e["node"] for e in events if e["event"] == "evict"]
    if [e["node"] for e in choices] != evicted:
        raise ValueError("choice and eviction mismatch")
    ranks = Counter()
    for e in choices:
        if e["strategy"] != STRATEGIES[policy] or int(e["better"]):
            raise ValueError(("wrong strategy or better alternative", e))
        rank = e["rank"][0] if isinstance(e["rank"], list) else "lru"
        if policy == "slru" and rank != int(
            e["hits"] >= POLICIES["slru"]["protected_threshold"]
        ):
            raise ValueError("wrong SLRU segment")
        if policy == "priority" and rank != e["priority"]:
            raise ValueError("priority mismatch")
        if policy == "tlru" and rank not in (-1, 0):
            raise ValueError("bad TLRU rank")
        ranks[rank] += 1
    return {
        "choices": len(choices),
        "contested": sum(e["alternatives"] > 0 for e in choices),
        "overrides_lru": sum(int(e["older"]) > 0 for e in choices),
        "ranks": json.dumps(ranks, sort_keys=True),
    }


def align(folder, key, trial, events, m):
    """Partition at first arrivals and verify each reported hit against the tree."""
    offset = 0
    previous = None
    batches = []
    for j, group in enumerate(m["orders"][trial[0]]):
        batch = load(folder / trial / f"{j}-{key}.json")
        expected = [s for i in group for s in m["requests"][i]]
        ids = set()
        for spec, row in zip(expected, batch["rows"], strict=True):
            if any(row[k] != v for k, v in spec.items()) or row["rid"] in ids:
                raise ValueError("unexpected or duplicate request")
            ids.add(row["rid"])
        if batch["peak"] != len(group) or (j and count(batch["before"]) != previous):
            raise ValueError("concurrency or counter discontinuity")
        previous = count(batch["after"])
        if batch["evicted"] is None and not batch["before"] and not batch["after"]:
            batch["evicted"] = 0
        if batch["evicted"] != previous - count(batch["before"]):
            raise ValueError("counter drift")
        stop = next(
            (
                i
                for i in range(offset, len(events))
                if events[i]["event"] == "arrival" and events[i]["rid"] not in ids
            ),
            len(events),
        )
        window = events[offset:stop]
        offset = stop
        arrivals = [e for e in window if e["event"] == "arrival"]
        if len(arrivals) != len(ids) or {e["rid"] for e in arrivals} != ids:
            raise ValueError("arrival mismatch")
        phases = {e["rid"]: e["refresh"] % 32 for e in arrivals}
        evidence = audit(batch, window)
        for row, ev in zip(batch["rows"], evidence, strict=True):
            ev["phase"] = phases[row["rid"]]
        batches.append((batch, evidence))
    if offset != len(events):
        raise ValueError("extra events")
    return batches


def score_cell(root, m, policy, cap):
    folder = root / policy / str(cap)
    verify(folder / "complete.sha256")
    expected = settings(m, policy, cap)
    model = load(folder / "settings.json")["model"]
    for device in ("cuda", "cpu"):
        info = load(folder / f"{device}.json")
        if info.get("radix_eviction_policy_config") is None:
            info["radix_eviction_policy_config"] = {}
        if info != {
            **expected,
            "model_path": model,
            "device": device,
            "dtype": "bfloat16",
            "random_seed": 32,
        }:
            raise ValueError(("wrong engine settings", info))
    key = {"policy": policy, "cap": cap}
    waves, requests, decisions = [], [], []
    streams = [trace_windows(folder, k, m["trials"]) for k in ("sim", "gpu")]
    for trial, se, ge in zip(m["trials"], *streams, strict=True):
        for backend, events in [("sim", se), ("gpu", ge)]:
            decisions.append(
                {
                    **key,
                    "trial": trial,
                    "backend": backend,
                    **verify_choices(events, policy),
                }
            )
        sim = align(folder, "sim", trial, se, m)
        gpu = align(folder, "gpu", trial, ge, m)
        for wave, ((s, sa), (g, ga)) in enumerate(zip(sim, gpu, strict=True), 1):
            info = {**key, "trial": trial, "wave": wave}
            stats = compare(s, g)
            diffs = stats.pop("differences")
            waves.append({**info, **stats, "mismatches": len(diffs)})
            for row, x, y in zip(s["rows"], sa, ga, strict=True):
                rec = {
                    **info,
                    "session": row["session"],
                    "turn": row["turn"],
                    "priority": row["priority"],
                    "prompt": row["prompt"],
                    "delta": x["hits"] - y["hits"],
                }
                for engine, e in [("sim", x), ("gpu", y)]:
                    rec.update(
                        {
                            engine + "_" + k: v
                            for k, v in e.items()
                            if k not in ("session", "turn")
                        }
                    )
                requests.append(rec)
    requests.sort(key=lambda r: (r["trial"], r["wave"], r["gpu_match"]))
    bad = [r for r in requests if r["delta"]]
    c = cell(policy, cap, waves)
    c.update(
        requests=len(requests),
        mismatches=len(bad),
        abs_request_pp=100 * sum(abs(r["delta"]) for r in bad) / c["total"],
        batch_mae_pp=mean(r["error_pp"] for r in waves),
        max_batch_pp=max(r["error_pp"] for r in waves),
        first_wave=bad[0]["wave"] if bad else None,
        first_session=bad[0]["session"] if bad else None,
        first_turn=bad[0]["turn"] if bad else None,
        sim_evicted=sum(r["sim_evicted"] for r in waves),
        gpu_evicted=sum(r["gpu_evicted"] for r in waves),
    )
    return c, waves, requests, decisions


def verify(path):
    subprocess.run(["sha256sum", "-c", "--quiet", str(path)], check=True)


def score(root):
    for name in ("inputs", "probability"):
        verify(root / (name + ".sha256"))
    m = load(root / "manifest.json")
    if m["policies"] != POLICIES or m["capacities"] != CAPS:
        raise ValueError("unexpected grid")
    cells, waves, requests, decisions = [], [], [], []
    for p, cap in itertools.product(POLICIES, CAPS):
        c, w, r, d = score_cell(root, m, p, cap)
        cells.append(c)
        waves.extend(w)
        requests.extend(r)
        decisions.extend(d)
    if len({(c["total"], c["requests"]) for c in cells}) != 1:
        raise ValueError("inconsistent workloads")
    summary = aggregate(cells)
    summary.update(
        requests_per_engine=len(requests),
        mismatches=sum(c["mismatches"] for c in cells),
        batch_mae_pp=mean(r["error_pp"] for r in waves),
        request_abs_pp=mean(c["abs_request_pp"] for c in cells),
        inputs_per_engine=sum(c["total"] for c in cells),
    )
    outputs = {
        "cells": cells,
        "waves": waves,
        "requests": requests,
        "decisions": decisions,
    }
    for name, rows in outputs.items():
        csv_write(root / (name + ".csv"), rows)
    with (root / "differences.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=requests[0])
        writer.writeheader()
        writer.writerows(r for r in requests if r["delta"])
    save(root / "summary.json", summary)
    files = [Path(p) for p in ("matrix_score.py", "audit4060.py", "blind_report.py")]
    files.extend(
        root / name
        for name in [
            "inputs.sha256",
            "summary.json",
            "differences.csv",
            *(k + ".csv" for k in outputs),
        ]
    )
    files.extend(
        root / p / str(c) / "complete.sha256"
        for p, c in itertools.product(POLICIES, CAPS)
    )
    (root / "results.sha256").write_text(
        "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n" for f in files)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("root", nargs="?", type=Path, help="sealed capture directory")
    source.add_argument(
        "--counts", type=Path, help="paired counts CSV, without event audit"
    )
    parser.add_argument(
        "--capacities", type=int, nargs="+", help="expected capacities for --counts"
    )
    args = parser.parse_args()
    if args.counts:
        with args.counts.open(encoding="utf-8-sig", newline="") as f:
            print(
                json.dumps(
                    score_counts(csv.DictReader(f), args.capacities or CAPS), indent=2
                )
            )
    elif args.capacities:
        parser.error("capture grid comes from the frozen manifest")
    else:
        score(args.root)
