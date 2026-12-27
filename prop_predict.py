"""Four seeded CPU trajectories per forecast. Enumerate controls before GPU access."""

import sys
import time
from itertools import combinations
from pathlib import Path

import streak_model as previous
from blind_trial import digest
from branch_capture import checked
from complex_trial import seal
from fit4060 import load
from joint_model import graph
from ordered_trial import validate_grid, verify_files, workdir
from prop_events import decorate
from prop_model import describe, interval, predict

MODES = ("full", "local", "generic", "no_tail", "center", "plain", "fixed", "previous")


def freeze(root):
    if (root / "gpu").exists():
        raise ValueError("outcomes available")
    paths = [
        Path(p)
        for p in [
            "prop_model.py",
            "prop_events.py",
            "prop_fit.py",
            "prop_extract.py",
            "prop_predict.py",
            "prop_score.py",
            "streak_model.py",
            "joint_model.py",
            "joint_score.py",
            "tail_score.py",
            "visibility_model.py",
            "presets/4060/streak.json",
        ]
    ]
    paths.extend(root / k for k in ["model.json", "capture.json"])
    seal(
        root / "locked.json",
        {
            "files": {str(p): digest(p) for p in paths},
            "primary": "full",
            "first": "1234",
            "modes": list(MODES),
            "strict": "mean excess <= 0.15 pp and all policy excess <= 0.3 pp and coverage >= 95% and at most 4 CPU replays per forecast. At least 63 of all 70 quartets.",
        },
    )


def evaluate(rows, policy, model, control):
    x = describe(rows, policy)

    def run(mode):
        return predict(x, model["tables"], mode)

    def band(y):
        return interval(y, model["calibration"])

    main = run("full")
    methods = {"full": band(main)}
    result = {
        "methods": methods,
        "seconds": sum(r["time"] for r in rows),
        "wall": sum(r["wall"] for r in rows),
        "n": x["n"],
    }
    if control:
        predictions = {"full": main}
        for mode in ("local", "generic", "no_tail", "plain", "center"):
            predictions[mode] = run(mode)
            methods[mode] = band(predictions[mode])
        methods["fixed"] = interval(main, model["calibration"], True)
        old = load(Path("presets/4060/streak.json"))
        methods["previous"] = previous.band(
            previous.forecast(rows, policy, old["prior"]), old["calibration"]
        )
        result["prob"] = {
            name: predictions[name]["prob"] for name in ["full", "local", "generic"]
        }
    return result


def generate(root, control):
    if (root / "gpu").exists():
        raise ValueError("outcomes available")
    lock = load(root / "locked.json")
    verify_files(lock["files"])
    verify_files(load(root / "capture.json"))
    m = load(root / "protocol.json")
    model = load(root / "model.json")
    if set(model["development"]) & {v for group in m["tags"].values() for v in group}:
        raise ValueError("development overlap")
    if control:
        validate_grid(root, "sim")
    else:
        files = load(root / "four.seal")
    nseeds = len(m["seeds"]) if control else 4
    out = {}
    for t in m["tags"]:
        links = graph(load(root / (t + ".json")))
        for tag, p, c in m["cases"]:
            if tag != t:
                continue
            rows = {}
            for i in range(1, nseeds + 1):
                w = workdir(root, "sim", "natural", i, t, p, c)
                if not control and checked(w) != files[str(w.relative_to(root))]:
                    raise ValueError("CPU seal")
                rows[i] = decorate(w, links, p)
            cases = {}
            for group in combinations(rows, 4):
                key = "".join(map(str, group))
                cases[key] = evaluate([rows[i] for i in group], p, model, control)
            out[t + "-" + p] = cases
            print(t, p, len(cases), flush=True)
    if control:
        seal(root / "predictions.json", out)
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
        seal(root / "cpu-only.json", out)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for mode in sys.argv[2:]:
        if mode == "freeze":
            freeze(root)
        elif mode in ("cpu", "predict"):
            generate(root, mode == "predict")
        else:
            raise ValueError(mode)
