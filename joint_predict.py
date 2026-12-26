"""Prefix-only stopping rule. Optional extra CPU scenarios and prior-method controls."""

import sys
import time
from pathlib import Path

from blind_trial import digest
from branch_capture import overlay
from complex_trial import seal
from fit4060 import load
from joint_model import choose, forecast, graph, interval, trace
from ordered_trial import capture, validate_grid, verify_files, workdir
from tail_model import bands, features, observe, predict


def freeze(root):
    if (root / "gpu").exists():
        raise ValueError("already evaluated")
    paths = [
        Path(f)
        for f in [
            "joint_model.py",
            "joint_predict.py",
            "joint_score.py",
            "joint_fit.py",
            "tail_score.py",
            "tail_model.py",
            "visibility_model.py",
            "presets/4060/tail.json",
        ]
    ]
    paths.extend(root / f for f in ["capture.json", "model.json"])
    seal(
        root / "locked.json",
        {
            "files": {str(p): digest(p) for p in paths},
            "primary": "adaptive",
            "definition": "mean of absolute errors minus mean of per-cell median-oracle errors, one prediction per cell",
            "goals": {
                "excess_pp": 0.05,
                "coverage": 0.95,
                "width": "mean below constant 95% benchmark",
                "cost": "compare sum of selected CPU replay seconds to fixed 5",
            },
        },
    )


def run_case(root, m, nodes, t, p, c, model, ov, control):
    links = graph(nodes)
    rows = []
    files = {}
    folders = []

    def sample_to(count):
        while len(rows) < count:
            folder = workdir(root, "sim", "natural", len(rows) + 1, t, p, c)
            files[str(folder.relative_to(root))] = capture(
                root, folder, nodes, m, "sim", p, c, ov, "natural"
            )
            folders.append(folder)
            rows.append(trace(folder, links, c))

    sample_to(3)
    if choose(rows) > 3:
        sample_to(5)
    sample_to(choose(rows))
    n = len(rows)
    prior = model["prior"]
    cal = model["calibration"]
    selected = forecast(rows, prior)
    methods = {}

    def add(name, x, mode="asym"):
        methods[name] = {
            "interval": interval(x, cal, mode),
            "count": x["samples"],
            "seconds": sum(r["time"] for r in rows[: x["samples"]]),
            "wall": sum(r["wall"] for r in rows[: x["samples"]]),
        }

    add("adaptive", selected)
    add("symmetric", selected, "sym")
    add("constant", selected, "constant")
    chain = forecast(rows, prior, "chain")
    add("no_order", chain)
    add("no_chain", forecast(rows, prior, "no_chain"))
    add("no_state", forecast(rows, prior, "raw"))
    if control:
        # These extra runs are never visible to the sequential decision.
        sample_to(5)
        add("joint3", forecast(rows[:3], prior))
        add("joint5", forecast(rows[:5], prior))
        add("median5", forecast(rows[:5], prior, "raw"))
        old = load(Path("presets/4060/tail.json"))
        x = features([observe(folder, "sim", nodes) for folder in folders[:5]])
        y = predict(x, old["risk"])
        v = bands(y, old["q"])
        a, b = v["full"], v["constant"]
        methods["previous"] = dict(
            methods["median5"], interval=[a[0], max(a[1], b[1]), min(a[2], b[2])]
        )
    return {
        "inputs": rows[0]["inputs"],
        "methods": methods,
        "files": files,
        "n": rows[0]["n"],
        "adaptive_n": n,
        "raw": selected["raw"],
        "prob": selected["prob"],
        "chain": chain["prob"],
        "totals": [r["total"] for r in rows],
    }


def predict_all(root, control=True):
    if (root / "gpu").exists():
        raise ValueError("outcomes already available")
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "locked.json")["files"])
    model = load(root / "model.json")
    m = load(root / "protocol.json")
    ids = {x for group in m["tags"].values() for x in group}
    if ids & set(model["development"]):
        raise ValueError("overlap")
    if control:
        validate_grid(root, "sim")
    ov = overlay(root)
    nodes = {tag: load(root / (tag + ".json")) for tag in m["tags"]}
    out = {}
    for t, p, c in m["cases"]:
        row = run_case(root, m, nodes[t], t, p, c, model, ov, control)
        key = f"{t}-{p}-{c}"
        out[key] = row
        print(key, row["adaptive_n"], flush=True)
    if control:
        seal(root / "predictions.json", out)
        files = {
            **load(root / "locked.json")["files"],
            **{
                str(root / f): digest(root / f)
                for f in ["locked.json", "sim.seal", "predictions.json"]
            },
        }
        for row in out.values():
            for k, sha in row["files"].items():
                files[str(root / k / "sealed.json")] = sha
        seal(root / "forecast.seal", files)
        print(
            "sealed", time.strftime("%F %T"), digest(root / "forecast.seal"), flush=True
        )
    else:
        seal(root / "cpu-only.json", out)


if __name__ == "__main__":
    r = Path(sys.argv[1]).resolve()
    for action in sys.argv[2:]:
        if action == "freeze":
            freeze(r)
        elif action in ("cpu", "predict"):
            predict_all(r, action == "predict")
        else:
            raise ValueError(action)
