"""Validate and seal CPU predictions including adaptive refinements, before scoring."""

import sys
from pathlib import Path
from statistics import median

from blind_trial import digest
from branch_capture import audit, checked
from branch_model import history
from branch_predict import key
from branch_refine import trigger
from fit4060 import load, save
from matrix_score import verify


def apply(rows, bridge):
    for i, f in enumerate(rows):
        if bridge and len(f["rows"]) != len(bridge[i]["rows"]):
            raise ValueError("bridge length")
        for j, r in enumerate(f["rows"]):
            r["pred"]["refined"] = r["pred"]["adaptive"]
            if bridge:
                other = bridge[i]["rows"][j]
                if r["digest"] != other["digest"]:
                    raise ValueError("unpaired adaptive branch")
                if trigger([{"rows": [r]}]):
                    r["mode"] = "refined"
                    r["pred"]["refined"] = median(
                        [other["hit"], r["hits"]["central"], r["hits"]["slow"]]
                    )
                    r["hits"]["bridge"] = other["hit"]
        f["totals"]["refined"] = sum(x["pred"]["refined"] for x in f["rows"])


def finalize(root, stage):
    grid = root / stage
    if stage == "blind":
        verify(root / "freeze.sha256")
    verify(grid / "predictions.sha256")
    result = load(grid / "predictions.json")
    extra = load(grid / "refined.json")
    if set(extra) != {k for k, v in result.items() if trigger(v)}:
        raise ValueError("branch set")
    for t, p, c in dict.fromkeys(
        (t, p, c) for _, t, p, c in load(grid / "protocol.json")["schedule"]
    ):
        ident = key(t, p, c)
        bridge = None
        if ident in extra:
            path = grid / "cpu" / t / p / str(c) / "bridge"
            if checked(path) != extra[ident] or load(path / "settings.json")[
                "clock"
            ] != digest(root / "bridge.json"):
                raise ValueError("bridge drift")
            bridge = history(
                *audit(path, load(grid / t / "manifest.json"), "sim", p)[:2]
            )
        apply(result[ident], bridge)
    save(grid / "final.json", result)
    sealed = [
        grid / n for n in ["final.json", "refined.json", "predictions.sha256"]
    ] + [Path("branch_finalize.py"), Path("branch_refine.py")]
    (grid / "final.sha256").write_text("".join(f"{digest(f)}  {f}\n" for f in sealed))
    print("CPU forecast", stage, digest(grid / "final.json"))


if __name__ == "__main__":
    finalize(Path(sys.argv[1]).resolve(), sys.argv[2])
