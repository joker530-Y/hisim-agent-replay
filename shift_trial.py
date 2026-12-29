"""Prepare a disjoint natural-concurrency trial, without changing past experiments."""

import fcntl
import shutil
import sys
from pathlib import Path

from blind_trial import digest
from complex_replay import compile_weka
from complex_trial import seal
from fetch_weka import ROOT, SHA
from fetch_weka import digest as file_sha
from fit4060 import load, save
from matrix_trial import POLICIES
from prop_trial import cpu
from shift_extreme import generate
from weka_data import dump, select

HISTORY = {
    "original": (13, ["d4f0aae9", "4cb074e3"]),
    "fork": (13, ["b699b717", "04dba6fe"]),
    "join": (13, ["fe1121fb", "eb48065a"]),
    "parallel": (13, ["7cd243f4", "a8fdbf3a"]),
    "long": (13, ["1007f04d", "471e3ed9"]),
    "fanout": (12, ["48f9644a", "00ca01c4"]),
    "paired": (12, ["9a7043c3", "e23f4f38"]),
    "branches": (9, ["99a5cdaf", "8ab0a089"]),
    "overlap": (9, ["bbb534b8", "cc95f570"]),
    "longfork": (9, ["58df1d60", "806f8753"]),
    "multifork": (9, ["1b577bfa", "85d465fa"]),
}
BLIND = {
    "crossing": ["e44d0557", "bb5f58b1", "786fc286"],
    "nested": ["117ebe75", "751372c9", "c3ffc2f9"],
}
EXTREME = ["burst", "resume"]
TAGS = {**{k: v for k, (_, v) in HISTORY.items()}, **BLIND, **{k: [] for k in EXTREME}}
SPLITS = {
    k: ("history" if k in HISTORY else "blind" if k in BLIND else "stress")
    for k in TAGS
}


def prepare(root):
    if (root / "capture.json").exists():
        raise ValueError("already prepared")
    root.mkdir(parents=True, exist_ok=True)
    src = Path("presets/4060/fork")
    for name in ("commit.txt", "feedback.json", "full-table.json"):
        shutil.copyfile(src / name, root / name)
    cfg = load(src / "config.json")
    cfg["predictor"]["database_path"] = str(root / "full-table.json")
    save(root / "config.json", cfg)
    m = load(src / "protocol.json")
    m["params"]["width"] = 7
    m.update(
        tags=TAGS,
        splits=SPLITS,
        widths={
            k: HISTORY[k][0] if k in HISTORY else 7 for k in TAGS if k not in EXTREME
        },
        cases=[[k, p, 49152] for k in TAGS for p in POLICIES],
        cpu={"natural": 8},
        seeds=[104729, 130363, 155921, 181081, 206369, 231701, 257053, 282089],
        jitter_s=0.003,
        gpu={"natural": 10},
        targets={
            "excess_pp": 0.15,
            "per_policy": 0.3,
            "strict_rate": 0.90,
            "samples": 4,
            "primary": [1, 2, 3, 4],
            "coverage": 0.95,
            "width": "mean width and 95% interval score vs previous and constant; report timing per four-sample forecast and total pool cost",
        },
        source=SHA,
    )
    if file_sha(ROOT / "traces.jsonl") != SHA:
        raise ValueError("source changed")
    prior = root / "prior.json"
    if not prior.exists():
        seal(
            prior,
            {
                str(p): digest(p)
                for name in ("protocol.json", "manifest.json")
                for p in Path("runs").rglob(name)
                if root not in p.resolve().parents
            },
        )
    ids = [k for group in BLIND.values() for k in group]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated ID")
    for path, sha in load(prior).items():
        text = Path(path).read_text()
        if digest(path) != sha or any(k in text for k in ids):
            raise ValueError(("overlap or prior protocol drift", path))
    for k, group in TAGS.items():
        nodes = (
            generate(k)
            if k in EXTREME
            else compile_weka(
                list(map(select, group)), **dict(m["params"], width=m["widths"][k])
            )
        )
        (root / (k + ".json")).write_text(dump(nodes))
        print(
            k, len(nodes), sum(len(n.get("input_ids", [])) for n in nodes), flush=True
        )
    save(root / "protocol.json", m)
    paths = [
        Path(n)
        for n in [
            "shift_trial.py",
            "shift_extreme.py",
            "prop_trial.py",
            "ordered_trial.py",
            "ordered_gate.py",
            "ordered_replay.py",
            "complex_replay.py",
            "matrix_trial.py",
            "matrix_probe.py",
            "branch_capture.py",
            "calibration/kv_probe.py",
            "calibration/step_cost.py",
            "complex_trial.py",
            "serve-matrix.sh",
            "stress.py",
            "matrix_score.py",
            "fit4060.py",
            "weka_data.py",
            "fetch_weka.py",
            "blind_report.py",
            "blind_trial.py",
        ]
    ]
    paths.extend(
        root / n
        for n in [
            "prior.json",
            "protocol.json",
            "commit.txt",
            "config.json",
            "feedback.json",
            "full-table.json",
            *[k + ".json" for k in TAGS],
        ]
    )
    seal(root / "capture.json", {str(f): digest(f) for f in paths})


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "ordered.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for action in sys.argv[2:]:
            if action == "setup":
                prepare(root)
            elif action in ("sim", "four"):
                cpu(root, action == "sim")
            else:
                raise ValueError(action)
