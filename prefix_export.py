"""Seal paired cross-workload predictions before any hardware scoring."""

import sys
import time
from pathlib import Path
from statistics import mean

from blind_trial import check, digest
from fit4060 import load, save
from prefix_model import fit, predict

ARMS = ("raw", "point", "chunks", "uniform", "local", "full")


def baseline(design, k):
    if k == "long":
        reference = load(Path(design["long_reference"]) / "reference.json")
        return reference["elapsed_s"], reference["volatile"]
    cut = Path(design["old_reference"][1])
    sources = [cut / "archive", cut]
    draws = [r for d in sources for r in load(d / "trajectories.json").values()]
    keys = sorted(
        key for key in draws[0]["rates"] if len({r["rates"][key] for r in draws}) > 1
    )
    return mean(
        load(d / "summary.json")["12"]["primary"]["elapsed_s"] for d in sources
    ), keys


def export(root):
    design = load(root / "design.json")
    files = [root / "design.json"]
    cohorts = {}
    roots = {}
    used = set()
    for tag, names in design["groups"].items():
        d = root / tag
        src = Path(load(d / "plan.json")["source"])
        check(src)
        manifest = load(src / "manifest.json")
        roots[tag] = {x["key"].split("/")[0] for x in manifest["windows"]}
        waves = load(d / "waves.json")
        files.extend([d / "waves.json", d / "plan.json"])
        groups = []
        for i, name in enumerate(names):
            f = d / f"features-{i}.json"
            sample = load(f)
            workers = sample["workers"]
            if (
                len(sample["draws"]) != 3
                or len(set(workers)) != 3
                or set(workers) & used
                or workers != load(Path(name) / "plan.json")["workers"]
                or any(set(x) != set(waves) for x in sample["draws"])
            ):
                raise ValueError(name)
            used.update(workers)
            groups.append(sample)
            files.append(f)
        cohorts[tag] = (waves, manifest["orders"], groups)
    if (
        len(used) != 60
        or len(roots["long"] | roots["short"]) != 72
        or roots["long"] & roots["short"]
    ):
        raise ValueError("overlap")
    for src, tag in [("long", "short"), ("short", "long")]:
        d = root / tag
        train, _, data = cohorts[src]
        start = time.perf_counter()
        model = fit(data, train)
        fit_seconds = time.perf_counter() - start
        waves, orders, groups = cohorts[tag]
        forecasts = []
        for group in groups:
            arms = {}
            for arm in ARMS:
                start = time.perf_counter()
                table = (
                    model if arm != "uniform" else {k: {"p_flip": 0.125} for k in model}
                )
                points, log = predict(
                    group["draws"],
                    waves,
                    orders,
                    table,
                    "full" if arm == "uniform" else arm,
                )
                duration = time.perf_counter() - start
                arms[arm] = points
            forecasts.append(
                {
                    "workers": group["workers"],
                    "arms": arms,
                    "risks": log,
                    "replay_s": group["elapsed"],
                    "extraction_s": group["extract"],
                    "prediction_s": duration,
                    "elapsed_s": group["elapsed"] + group["extract"] + duration,
                }
            )
        # Neither the baseline nor the variability mask is available to predict().
        seconds, keys = baseline(design, tag)
        dest = d / "forecasts.json"
        save(
            dest,
            {
                "source": src,
                "table": model,
                "fit_seconds": fit_seconds,
                "groups": forecasts,
                "fixed12_s": seconds,
                "volatile": keys,
            },
        )
        files.append(dest)
    save(root / "sealed.json", {str(f.relative_to(root)): digest(f) for f in files})
    print("sealed", digest(root / "sealed.json"))


if __name__ == "__main__":
    export(Path(sys.argv[1]))
