"""Construct fixed per-request predictions without opening hardware results."""

import sys
from itertools import product
from pathlib import Path

from blind_trial import CAPS, digest
from complex_trial import check_grid, seal, verify
from fit4060 import load
from matrix_trial import POLICIES
from visibility_model import features, forecast, sample, topology


def variants(params):
    return {
        "clock_first": None,
        "median": {},
        "shared_atomic": dict(params, shared=True),
        "shared_chunk": dict(params, shared=True, chunked=True),
        "parent": dict(params, parent=True),
        "full_atomic": dict(params, shared=True, parent=True),
        "full": dict(params, shared=True, chunked=True, parent=True),
    }


def grid():
    return product(POLICIES, CAPS)


def build(folder):
    verify(folder)
    check_grid(folder, "sim")
    clock = load(folder / "feedback.json")
    nodes = load(folder / "nodes.json")
    edges = topology(nodes)
    out = {}
    for p, c in grid():
        traces = [
            sample(folder / "sim" / str(i) / p / str(c), clock) for i in (1, 2, 3)
        ]
        out[f"{p}-{c}"] = features(nodes, traces, edges)
    return out


def plans(data, params):
    pred = {}
    for name, opts in variants(params).items():
        if opts is None:
            by = {k: {"hits": d["cases"][0]["hits"]} for k, d in data.items()}
        else:
            by = forecast(data, **opts)
        pred[name] = {k: v["hits"] for k, v in by.items()}
        if name == "full":
            recovery = {
                k: {
                    "start": d["eta"],
                    "prefix": d["previous_prefix"],
                    "probability": by[k]["survival"],
                }
                for k, d in data.items()
                if d["resume"]
            }
    return {
        "plans": pred,
        "recovery": recovery,
        "inputs": {
            k: [d["cases"][0]["digest"], d["cases"][0]["prompt"]]
            for k, d in data.items()
        },
    }


def frozen(root):
    frozen = load(root / "locked.json")
    for path, sha in frozen["files"].items():
        if digest(path) != sha:
            raise ValueError(("frozen source changed", path))
    return frozen


def signatures(root, tag):
    return {
        f: digest(root / tag / f)
        for f in ["sim.json", "features.json", "predictions.json", "freeze.json"]
    }


def predict(root, tag):
    config = frozen(root)
    if tag not in config["blind"]:
        raise ValueError("not predeclared")
    data = build(root / tag)
    results = {key: plans(d, config["params"]) for key, d in data.items()}
    seal(root / tag / "features.json", data)
    seal(root / tag / "predictions.json", results)
    seal(
        root / tag / "precommit.json",
        {"signatures": signatures(root, tag), "lock": digest(root / "locked.json")},
    )
    print("predictions sealed", tag, digest(root / tag / "precommit.json"), flush=True)


def verify_predictions(root):
    for tag in frozen(root)["blind"]:
        if load(root / tag / "precommit.json") != {
            "signatures": signatures(root, tag),
            "lock": digest(root / "locked.json"),
        }:
            raise ValueError("prediction drift")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for tag in sys.argv[2:]:
        predict(root, tag)
