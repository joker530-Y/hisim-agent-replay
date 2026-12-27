"""Run the fixed-four control on CPU or audit sensitivity after evaluation."""

import sys
from pathlib import Path

from blind_report import csv_write
from branch_capture import overlay
from complex_trial import seal
from fit4060 import load
from joint_model import graph, trace
from ordered_trial import capture, validate_grid, verify_files, workdir
from streak_model import band, forecast


def control(rows, p, model):
    if len(rows) != 4:
        raise ValueError("exactly four CPU runs required")
    return {
        "interval": band(forecast(rows, p, model["prior"]), model["calibration"]),
        "samples": 4,
        "wall": sum(r["wall"] for r in rows),
        "seconds": sum(r["time"] for r in rows),
    }


def run(root, audit):
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "locked.json")["files"])
    if audit:
        verify_files(load(root / "forecast.seal"))
        for device in ("sim", "gpu"):
            validate_grid(root, device)
        original = load(root / "predictions.json")
    else:
        if (root / "gpu").exists():
            raise ValueError("outcomes already available")
        ov = overlay(root)
    m = load(root / "protocol.json")
    model = load(root / "model.json")
    if set(model["development"]) & {k for v in m["tags"].values() for k in v}:
        raise ValueError("development overlap")
    nodes = {t: load(root / (t + ".json")) for t in m["tags"]}
    results = {}
    sensitivity = []
    for t, p, c in m["cases"]:
        links = graph(nodes[t])
        rows = []
        for i in range(1, 6 if audit else 5):
            w = workdir(root, "sim", "natural", i, t, p, c)
            if not audit:
                capture(root, w, nodes[t], m, "sim", p, c, ov, "natural")
            rows.append(trace(w, links, c))
        name = f"{t}-{p}"
        results[name] = dict(n=rows[0]["n"], **control(rows[:4], p, model))
        if not audit:
            continue
        if results[name] != {
            "n": original[name]["n"],
            **original[name]["methods"]["fixed4"],
        }:
            raise ValueError("fixed-four forecast changed")
        for i in range(5):
            x = control(rows[:i] + rows[i + 1 :], p, model)
            sensitivity.append(
                {
                    "tag": t,
                    "policy": p,
                    "cap": c,
                    "omit": i + 1,
                    "point": x["interval"][0],
                    "lo": x["interval"][1],
                    "hi": x["interval"][2],
                    "seconds": x["seconds"],
                    "wall": x["wall"],
                }
            )
    if not audit:
        seal(root / "four.json", results)
        return
    csv_write(root / "streak-sensitivity.csv", sensitivity)


if __name__ == "__main__":
    if sys.argv[2] not in ("cpu", "audit"):
        raise ValueError("expected cpu or audit")
    run(Path(sys.argv[1]).resolve(), sys.argv[2] == "audit")
