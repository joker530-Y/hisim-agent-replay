"""Standalone CPU forecast for a new Weka workload or sealed local CPU traces."""

import argparse
import json
import os
import shutil
from pathlib import Path

from complex_replay import compile_weka
from complex_trial import capture, overlay
from fit4060 import load, save
from matrix_trial import POLICIES
from visibility_model import features, sample, topology
from visibility_predict import plans
from weka_data import dump, select


def infer(folder, policy, capacity, params):
    nodes = load(folder / "nodes.json")
    clock = load(folder / "feedback.json")
    traces = [
        sample(folder / "sim" / str(i) / policy / str(capacity), clock)
        for i in (1, 2, 3)
    ]
    data = features(nodes, traces, topology(nodes))
    result = plans(data, params)
    hits = result["plans"]["full"]
    total = sum(v[1] for v in result["inputs"].values())
    return {
        "policy": policy,
        "capacity": capacity,
        "prompt": total,
        "hits": hits,
        "hit_pct": 100 * sum(hits.values()) / total,
        "recovery": result["recovery"],
    }


def fresh(args):
    root = args.dest.resolve()
    root.mkdir(parents=True, exist_ok=False)
    base = args.release / "fork"
    protocol = load(base / "protocol.json")
    nodes = compile_weka([select(k) for k in args.roots], **protocol["params"])
    (root / "nodes.json").write_text(dump(nodes))
    cfg = load(base / "config.json")
    cfg["predictor"]["database_path"] = str(root / "full-table.json")
    save(root / "config.json", cfg)
    for name in ("feedback.json", "full-table.json", "commit.txt"):
        shutil.copyfile(base / name, root / name)
    ov = overlay(root)
    for i in (1, 2, 3):
        work = root / "sim" / str(i) / args.policy / str(args.capacity)
        capture(root, work, nodes, protocol, "sim", args.policy, args.capacity, ov)
    return root


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("capacity", type=int, choices=[49152, 81920, 114688])
    parser.add_argument("--reuse", choices=["fork", "join"])
    parser.add_argument("--roots", nargs="+")
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    if bool(args.reuse) == bool(args.roots) or (args.roots and not args.dest):
        parser.error("use --reuse TAG or --roots IDs --dest NEW_FOLDER")
    params = load(args.release / "locked.json")["params"]
    folder = args.release / args.reuse if args.reuse else fresh(args)
    result = infer(folder, args.policy, args.capacity, params)
    if not args.reuse:
        save(folder / "forecast.json", result)
    print(json.dumps(result))
