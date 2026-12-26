"""Prepare a disjoint natural-concurrency trial, without changing past experiments."""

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
from weka_data import dump, select

TAGS = {"fanout": ["48f9644a", "00ca01c4"], "paired": ["9a7043c3", "e23f4f38"]}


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
    m["params"]["width"] = 12
    m.update(
        tags=TAGS,
        cases=[[k, p, c] for k in TAGS for p in POLICIES for c in [49152, 81920]],
        cpu={"natural": 5},
        gpu={"natural": 10},
        targets={
            "excess_pp": 0.05,
            "coverage": 0.95,
            "width": "mean width and 95% interval score vs previous and constant; compare CPU cost vs five fixed samples",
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
    ids = [k for group in TAGS.values() for k in group]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated ID")
    for path, sha in load(prior).items():
        text = Path(path).read_text()
        if digest(path) != sha or any(k in text for k in ids):
            raise ValueError(("overlap or prior protocol drift", path))
    for k, group in TAGS.items():
        nodes = compile_weka(list(map(select, group)), **m["params"])
        (root / (k + ".json")).write_text(dump(nodes))
        print(
            k, len(nodes), sum(len(n.get("input_ids", [])) for n in nodes), flush=True
        )
    save(root / "protocol.json", m)
    paths = [
        Path(n)
        for n in [
            "joint_trial.py",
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
    prepare(Path(sys.argv[1]).resolve())
