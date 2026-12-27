"""Prepare a disjoint natural-concurrency trial, without changing past experiments."""

import fcntl
import random
import shutil
import sys
import time
from pathlib import Path

import ordered_trial as runner
from blind_trial import digest
from complex_replay import compile_weka
from complex_trial import seal
from fetch_weka import ROOT, SHA
from fetch_weka import digest as file_sha
from fit4060 import load, save
from matrix_trial import POLICIES
from weka_data import dump, select

TAGS = {"longfork": ["58df1d60", "806f8753"], "multifork": ["1b577bfa", "85d465fa"]}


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
    m["params"]["width"] = 9
    m.update(
        tags=TAGS,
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


def scenario(nodes, m, rep):
    """Bounded CPU-only dispatch delay. Preserve all dependency edges and tokens."""
    rng = random.Random(m["seeds"][rep - 1])
    return [
        dict(n, gap=n["gap"] + rng.random() * m["jitter_s"]) if "turn" in n else n
        for n in nodes
    ]


def cpu(root, full):
    runner.verify_files(load(root / "capture.json"))
    m = load(root / "protocol.json")
    if (root / "gpu").exists():
        raise ValueError("GPU already evaluated")
    nodes = {t: load(root / (t + ".json")) for t in m["tags"]}
    ov = runner.overlay(root)
    labels = {}
    for mode, i, t, p, c in runner.jobs(m, "cpu"):
        if not full and i not in m["targets"]["primary"]:
            continue
        w = runner.workdir(root, "sim", mode, i, t, p, c)
        labels[str(w.relative_to(root))] = runner.capture(
            root, w, scenario(nodes[t], m, i), m, "sim", p, c, ov, mode
        )
    runner.verify_files(load(root / "capture.json"))
    seal(root / ("sim.seal" if full else "four.seal"), labels)
    print("sealed sim", len(labels), time.strftime("%F %T"), flush=True)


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
