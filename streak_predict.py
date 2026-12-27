"""Sequential CPU-only replay. Seal the primary and all controls before GPU access."""

import sys
import time
from pathlib import Path

import joint_model as old
from blind_trial import digest
from branch_capture import overlay
from complex_trial import seal
from fit4060 import load
from ordered_trial import capture, validate_grid, verify_files, workdir
from streak_model import band, choose, forecast


def freeze(root):
    if (root / "gpu").exists():
        raise ValueError("already evaluated")
    files = [
        Path(p)
        for p in (
            "streak_model.py",
            "streak_predict.py",
            "streak_fit.py",
            "streak_score.py",
            "streak_trace.py",
            "joint_model.py",
            "joint_score.py",
            "tail_model.py",
            "tail_score.py",
            "visibility_model.py",
            "presets/4060/joint.json",
        )
    ]
    files.extend([root / "model.json", root / "capture.json"])
    seal(
        root / "locked.json",
        {
            "files": {str(p): digest(p) for p in files},
            "primary": "risk",
            "definition": "equal-weight MAE minus sample median oracle MAE per cell",
            "goals": {
                "excess_pp": 0.2,
                "coverage": 0.95,
                "width": "mean below fixed",
                "time": "selected replay sum below five samples",
            },
        },
    )


def methods(rows, p, model, controls):
    table, params = model["prior"], model["calibration"]
    count = choose(rows, p)
    if len(rows) < count or (controls and len(rows) != 5):
        raise ValueError("incomplete samples")
    main = forecast(rows[:count], p, table)
    out = {}

    def put(name, k, interval):
        out[name] = {
            "samples": k,
            "interval": interval,
            "seconds": sum(x["time"] for x in rows[:k]),
            "wall": sum(x["wall"] for x in rows[:k]),
        }

    put("risk", count, band(main, params))
    if controls:
        put("constant", count, band(main, params, True))
        for mode in ("unadjusted", "memoryless", "binary", "empirical"):
            put(mode, count, band(forecast(rows[:count], p, table, mode), params))
        for k in (3, 4, 5):
            put("fixed" + str(k), k, band(forecast(rows[:k], p, table), params))
        legacy = load(Path("presets/4060/joint.json"))
        k = min(5, old.choose(rows))
        x = old.forecast(rows[:k], legacy["prior"])
        put("previous", k, old.interval(x, legacy["calibration"]))
        k = (
            3
            if max(r["total"] for r in rows[:3]) - min(r["total"] for r in rows[:3])
            < 0.0035 * main["n"]
            else 5
        )
        put("spread", k, out["fixed" + str(k)]["interval"])
    # Reference scenario nearest the selected center. No GPU ranks or labels used.
    ref = min(range(count), key=lambda i: abs(rows[i]["total"] - main["point"])) + 1
    return {
        "n": main["n"],
        "methods": out,
        "reference": ref,
        "inputs": rows[0]["inputs"],
        "stats": main["stats"],
        "events": main["events"],
    }


def predict(root, controls):
    if (root / "gpu").exists():
        raise ValueError("GPU outcomes available")
    verify_files(load(root / "capture.json"))
    lock = load(root / "locked.json")
    verify_files(lock["files"])
    if controls:
        validate_grid(root, "sim")
    m = load(root / "protocol.json")
    model = load(root / "model.json")
    if set(model["development"]) & {k for group in m["tags"].values() for k in group}:
        raise ValueError("overlap")
    nodes = {t: load(root / (t + ".json")) for t in m["tags"]}
    ov = overlay(root)
    result = {}
    for t, p, c in m["cases"]:
        links = old.graph(nodes[t])
        rows = []
        for i in range(1, 6):
            w = workdir(root, "sim", "natural", i, t, p, c)
            capture(root, w, nodes[t], m, "sim", p, c, ov, "natural")
            rows.append(old.trace(w, links, c))
            if not controls and i >= 3 and choose(rows, p) == i:
                break
        name = f"{t}-{p}"
        result[name] = methods(rows, p, model, controls)
        print(name, result[name]["methods"]["risk"]["samples"], flush=True)
    if controls:
        seal(root / "predictions.json", result)
        seal(
            root / "forecast.seal",
            {
                **lock["files"],
                **{
                    str(root / f): digest(root / f)
                    for f in ["locked.json", "sim.seal", "predictions.json"]
                },
            },
        )
        print(
            "sealed", time.strftime("%F %T"), digest(root / "forecast.seal"), flush=True
        )
    else:
        seal(root / "cpu-only.json", result)


if __name__ == "__main__":
    r = Path(sys.argv[1]).resolve()
    for action in sys.argv[2:]:
        if action == "freeze":
            freeze(r)
        elif action in ("predict", "cpu"):
            predict(r, action == "predict")
        else:
            raise ValueError(action)
