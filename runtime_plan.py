"""Pre-register the two-workload timeline, before accessing any new outcomes."""

import shutil
import sys
from pathlib import Path

from blind_trial import check
from fit4060 import load, save
from prefix_export import baseline
from prefix_model import fit


def initialize(root):
    archive = Path(Path("calibration/prefix.txt").read_text().strip())
    design = load(archive / "design.json")
    sessions = {}
    schedule = []
    for idx in range(10):
        for tag in ("short", "long") if idx % 2 == 0 else ("long", "short"):
            prior = Path(design["groups"][tag][idx])
            cfg = load(prior / "plan.json")
            src = Path(cfg["source"])
            workers = cfg["workers"]
            if idx == 0:
                check(src)
                sessions[tag] = {
                    r["key"].split("/")[0]
                    for r in load(src / "manifest.json")["windows"]
                }
                other = "long" if tag == "short" else "short"
                train = archive / other
                table = fit(
                    [load(train / f"features-{i}.json") for i in range(10)],
                    load(train / "waves.json"),
                )
                fixed12, keys = baseline(design, tag)
                save(
                    root / f"{tag}.json",
                    {
                        "other": other,
                        "table": table,
                        "fixed12": fixed12,
                        "volatile": keys,
                    },
                )
            name = f"{idx + 1:02}-{tag}"
            d = root / name
            d.mkdir()
            save(
                d / "plan.json",
                {
                    "source": str(src),
                    "workers": workers,
                    "tag": tag,
                    "draws": 3,
                    "validation": [
                        k + str(idx + 1) for k in ("AB" if idx % 2 == 0 else "BA")
                    ],
                    "round": idx + 1,
                    "capacity": 81920,
                    "prior_features": str(archive / tag / f"features-{idx}.json"),
                },
            )
            shutil.copyfile(prior / "profile.json", d / "profile.json")
            schedule.append(name)
    if (
        len(sessions["short"] | sessions["long"]) != 72
        or sessions["short"] & sessions["long"]
    ):
        raise ValueError("root overlap")
    save(
        root / "protocol.json",
        {
            "schedule": schedule,
            "primary": "10 paired seed-time windows per workload, score each on its own 20 fresh waves",
            "strict": "MAE <0.8 pp, total and prespecified volatile coverage >=0.9 per window",
            "secondary": "Group consecutive rounds 1-3,4-6,7-10 for repeated-hardware sensitivity",
            "timing": "first probe through last simulation including both synthetic holdouts and barrier waits, plus extraction and prediction, exclude server startup and offline audit",
            "reference": "same worker seeds and prior simulated traces with fixed RTX4060 clock; no historical hardware labels",
            "state": "train on synthetic bursts only, update at each order. Static cross-workload risk is fitted solely from simulator features.",
        },
    )
    print(root, flush=True)


if __name__ == "__main__":
    initialize(Path(sys.argv[1]))
