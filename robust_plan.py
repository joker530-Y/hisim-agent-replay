"""Pre-register root-disjoint two-turn Weka comparisons without reading outcomes."""

import json
import shutil
import sys
from collections import defaultdict
from itertools import pairwise, product
from pathlib import Path
from random import Random

from blind_trial import CAPS, digest
from fetch_weka import SHA
from fetch_weka import digest as source_digest
from fit4060 import load, save
from holdout import EXCLUDE, REV
from matrix_trial import POLICIES, prepared

TAGS = ("mixed", "long")
ROUNDS = (1, 2, 3)
SEED = 20271225


def pool(events, seen):
    candidates = defaultdict(list)
    for a, b in pairwise(events):
        key = a["session_id"]
        if (
            key[:8] in seen
            or key != b["session_id"]
            or a["event_index"] + 1 != b["event_index"]
            or b.get("tool_gap_s") is None
            or not 0 <= b["tool_gap_s"] <= 8
        ):
            continue
        if any(
            e["type"] == "subagent"
            or not 2048 <= e["in"] <= 32000
            or e["out"] <= 0
            or e["in"] + e["out"] > 32640
            for e in (a, b)
        ):
            continue
        if a["out"] + b["out"] > 2000:
            continue
        candidates[key.split("/")[0]].append(
            {
                "key": key,
                "start": a["event_index"],
                "length": 2,
                "inputs": [a["in"], b["in"]],
                "outputs": [a["out"], b["out"]],
                "gap": b["tool_gap_s"],
            }
        )
    ranked = []
    for options in candidates.values():
        row = min(
            options, key=lambda w: (sum(w["outputs"]), w["gap"], w["key"], w["start"])
        )
        if sum(row["inputs"]) >= 7168:
            ranked.append(row)
    return sorted(ranked, key=lambda w: (sum(w["inputs"]), w["key"]))


def manifests():
    seen = set(EXCLUDE)
    sources = {}
    for path in sorted(Path("runs").glob("*/manifest.json")) + sorted(
        Path("runs").glob("*/*/manifest.json")
    ):
        wins = load(path).get("windows", [])
        if wins:
            seen.update(w["key"][:8] for w in wins)
            sources[str(path)] = digest(path)
    with open("data/events.jsonl") as f:
        windows = pool(map(json.loads, f), seen)
    if len(windows) != 24 or len({w["key"][:8] for w in windows} - seen) != 24:
        raise ValueError(
            ("blind pool changed, reuse frozen plan for a repeat", len(windows))
        )
    return windows, sorted(seen), sources


def schedule():
    order = []
    for rep in ROUNDS:
        jobs = list(product(POLICIES, CAPS))
        Random(SEED + rep).shuffle(jobs)
        for j, (p, c) in enumerate(jobs):
            for tag in TAGS if (rep + j) % 2 else TAGS[::-1]:
                order.append((rep, tag, p, c))
    return order


def freeze(out, source):
    if source_digest(Path("data/traces.jsonl")) != SHA:
        raise ValueError("source checksum")
    if (out / "protocol.json").exists():
        raise ValueError("refuse to change a locked protocol")
    old = load(source / "manifest.json")
    if (
        old["policies"] != POLICIES
        or old["capacities"] != CAPS
        or old["revision"] != REV
    ):
        raise ValueError("baseline drift")
    windows, seen, sources = manifests()
    for name in [
        "feedback.json",
        "full-table.json",
        "probability.sha256",
        "frozen-probability.tar.gz",
    ]:
        shutil.copyfile(source / name, out / name)
    cfg = load(source / "config.json")
    cfg["predictor"]["database_path"] = str(out.resolve() / "full-table.json")
    save(out / "config.json", cfg)
    for i, tag in enumerate(TAGS):
        group = windows[12 * i : 12 * (i + 1)]
        Random(SEED + 100 + i).shuffle(group)
        order = [list(range(j, j + 4)) for j in (0, 4, 8)]
        m = {
            k: old[k]
            for k in (
                "capacities",
                "policies",
                "clock",
                "revision",
                "stagger_s",
                "trials",
            )
        }
        m.update(
            windows=group,
            priority_by_slot=[j % 4 for j in range(12)],
            orders={"A": order + [order[-1]]},
            seed=SEED + 100 + i,
            tag=tag,
        )
        m["requests"] = [[s for s, _ in plan] for plan in prepared(m)]
        for w, plan in zip(group, m["requests"], strict=True):
            if plan[1]["gap"] != w["gap"] or plan[0]["gap"] != 0:
                raise ValueError("unexpected replay gap")
        for rep in ROUNDS:
            dest = out / f"r{rep}-{tag}"
            dest.mkdir()
            save(dest / "manifest.json", m)
        print(
            tag,
            "unique input/output",
            *[sum(sum(w[k]) for w in group) for k in ("inputs", "outputs")],
            flush=True,
        )
    protocol = {
        "baseline": str(source),
        "revision": REV,
        "prior_manifests": sources,
        "excluded_prefixes": seen,
        "seed": SEED,
        "schedule": schedule(),
        "limits_pp": {"mean": 0.3, "policy": 0.5, "single": 1.0},
        "pass_fraction": 0.95,
        "primary": "equal mean over 72 absolute differences of pooled token hit percentages; one fresh GPU and one CPU per cell. Single pass <=1 pp. Also report <=0.3 pp and all-goal round counts.",
        "stability": "check mean, every policy mean, maximum, fraction for each 24-cell round and 12-cell workload-round separately",
        "noise": "same workload, policy and capacity; all three pairwise GPU absolute percentage point differences, range, sample SD, and in-sample fixed median absolute deviation. Also at batch level.",
        "isolation": "all three rounds use the same 24 unseen roots and fixed order; model and data frozen; score after all captures. No real hit or timing feedback.",
    }
    save(out / "protocol.json", protocol)
    with (out / "schedule").open("w") as f:
        for rep, tag, p, c in schedule():
            print(
                f"r{rep}-{tag}",
                p,
                c,
                json.dumps(POLICIES[p], separators=(",", ":")),
                file=f,
            )


if __name__ == "__main__":
    freeze(*map(Path, sys.argv[1:]))
