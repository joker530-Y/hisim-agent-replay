"""Run a frozen case with a single live CPU server. No reference server or labels."""

import argparse
import os
import tempfile
from pathlib import Path

from branch_capture import audit, capture, checked, overlay
from branch_finalize import apply
from branch_guard import decide
from branch_model import forecast, history
from branch_refine import trigger
from branch_sim import jobs
from fit4060 import load, save
from matrix_score import verify
from matrix_trial import CAPS, POLICIES


def predict_case(root, stage, tag, policy, cap):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("freeze", "base", "split", "sim"):
        verify(root / (name + ".sha256"))
    manifest = load(root / stage / tag / "manifest.json")
    work = Path(tempfile.mkdtemp(prefix="cpu-only-", dir=root))
    print(work, flush=True)
    ov = overlay(root)

    def scenario(name):
        folder = work / name
        capture(root, stage, tag, policy, cap, folder, ov, root / (name + ".json"))
        checked(folder)
        return history(*audit(folder, manifest, "sim", policy)[:2])

    # Serialize launches so two concurrent model servers cannot share one port.
    traces = {name: scenario(name) for name in jobs(stage, policy)}
    waves = forecast(traces)
    bridge = scenario("bridge") if trigger(waves) else None
    apply(waves, bridge)
    choice = decide(waves)
    total = sum(w["input"] for w in waves)
    result = {
        **choice,
        "input": total,
        "hit_pct": 100 * choice["point"] / total,
        "simulations": len(traces) + int(bridge is not None),
    }
    save(work / "prediction.json", result)
    save(work / "trace.json", waves)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("load", choices=["shorter", "longer", "mixed", "long"])
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("capacity", type=int, choices=CAPS)
    args = parser.parse_args()
    grid = "dev" if args.load in ("mixed", "long") else "blind"
    predict_case(args.root.resolve(), grid, args.load, args.policy, args.capacity)
