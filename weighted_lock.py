"""Root-disjoint Weka holdout, locked before both hardware and simulated runs."""

import json
import shutil
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from random import Random

from blind_trial import FILES, check, digest
from fetch_weka import SHA
from fetch_weka import digest as file_sha
from fit4060 import load, save
from holdout import EXCLUDE, REV, plans
from weighted_calibration import fit


def choose(events, seen):
    pools = defaultdict(list)
    for a, b in pairwise(events):
        key = a["session_id"]
        root = key.split("/")[0]
        if (
            root[:8] in seen
            or key != b["session_id"]
            or b["event_index"] != a["event_index"] + 1
            or b.get("tool_gap_s") is None
            or not 0 <= b["tool_gap_s"] <= 3
        ):
            continue
        if not all(
            e["type"] != "subagent"
            and 4096 <= e["in"] <= 32000
            and e["out"] > 0
            and e["in"] + e["out"] <= 32640
            for e in (a, b)
        ):
            continue
        if a["out"] + b["out"] <= 800:
            pools[root].append(
                {
                    "key": key,
                    "start": a["event_index"],
                    "length": 2,
                    "inputs": [a["in"], b["in"]],
                    "outputs": [a["out"], b["out"]],
                }
            )
    rng = Random(20271224)
    return [rng.choice(v) for k, v in sorted(pools.items())]


def setup(root, budget):
    old = Path(load(budget / "plan.json")["source"])
    check(old)
    if file_sha(Path("data/traces.jsonl")) != SHA:
        raise ValueError("Weka source changed")
    seen = set(EXCLUDE)
    sources = []
    for path in sorted(Path("runs").rglob("manifest.json")):
        meta = load(path)
        seen.update(w["key"][:8] for w in meta["windows"])
        sources.append(str(path))
    with open("data/events.jsonl") as src:
        windows = choose(map(json.loads, src), seen)
    if len(windows) != 36 or len({w["key"][:8] for w in windows} - seen) != 36:
        raise ValueError("expected 36 new roots, do not reuse a holdout")
    orders = {}
    for name, seed in [("A", 20274061), ("B", 20274062)]:
        slots = list(range(36))
        Random(seed).shuffle(slots)
        groups = [slots[i : i + 4] for i in range(0, 36, 4)]
        orders[name] = groups + [groups[-1]]
    if {tuple(sorted(g)) for g in orders["A"]} & {
        tuple(sorted(g)) for g in orders["B"]
    }:
        raise ValueError("duplicate group")
    manifest = {
        "revision": REV,
        "windows": windows,
        "orders": orders,
        "excluded": sorted(seen),
        "prior_manifests": sources,
        "selection_seed": 20271224,
        "order_seeds": [20274061, 20274062],
        "sha256": SHA,
    }
    plans(manifest)
    save(root / "manifest.json", manifest)
    (root / "81920").mkdir()
    inputs = ["feedback.json", "81920/settings.json", "full-table.json", "commit.txt"]
    for name in inputs:
        shutil.copyfile(old / name, root / name)
    cfg = load(old / "config.json")
    cfg["predictor"]["database_path"] = str(root / "full-table.json")
    save(root / "config.json", cfg)
    shutil.copyfile(budget / "profile.json", root / "profile.json")
    residual = fit(budget)
    save(root / "transfer.json", residual)
    validation = ["A1", "B1", "B2", "A2", "A3", "B3"]
    seeds = list(range(20001, 20031, 3))
    plan = {
        "source": str(root),
        "validation": validation,
        "seeds": seeds,
        "budget": str(budget),
        "capacity": 81920,
        "target": 0.9,
        "primary": "uncertainty dispatch + weighted modes + transferred interval",
        "threshold": "MAE < 0.8 pp and coverage >= 90% of all 60 per seed group. Also report joint pass with volatile coverage >= 90%.",
        "volatile": "positive span in first 12 complete pilot pairs (first four groups). Report >2 pp and GPU-variable separately. Empty is undefined.",
        "time": "mean first flush to final event across ten runs vs sum of first four three-pair pilot spans without startup. Report also rolling four-block reference.",
        "budget_metric": "mean of A and B counts. Three initial plus zero or three single continuations per group.",
    }
    save(root / "plan.json", plan)
    inputs += [
        "manifest.json",
        "config.json",
        "profile.json",
        "transfer.json",
        "plan.json",
    ]
    for i in seeds:
        d = root / str(i)
        d.mkdir()
        save(
            d / "plan.json",
            {
                "source": str(root),
                "workers": [i, i + 1, i + 2],
                "draws": 3,
                "capacity": 81920,
                "target": 0.9,
            },
        )
        shutil.copyfile(root / "profile.json", d / "profile.json")
        inputs.extend([f"{i}/plan.json", f"{i}/profile.json"])
    code = FILES + [
        "adaptive.py",
        "adaptive_worker.py",
        "weighted_modes.py",
        "weighted_calibration.py",
        "weighted_lock.py",
        "weighted_worker.py",
        "run-weighted.sh",
        "risk-worker.sh",
        "budget_predict.py",
        "calibration/jitter.py",
        "risk_run.py",
        "risk_model.py",
        "budget_study.py",
        "risk_report.py",
        "audit4060.py",
    ]
    save(
        root / "freeze.json",
        {
            "code": {k: digest(k) for k in code},
            "files": {k: digest(root / k) for k in inputs},
        },
    )
    check(root)
    print(
        "locked",
        len(windows),
        len(seen),
        residual,
        digest(root / "freeze.json"),
        flush=True,
    )


if __name__ == "__main__":
    setup(Path(sys.argv[1]), Path(sys.argv[2]))
