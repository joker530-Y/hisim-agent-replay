"""Lock disjoint workloads, pilot IDs and fresh validation runs."""

import shutil
import sys
from pathlib import Path

from blind_trial import check, digest
from fit4060 import load, save


def roots(folder):
    return {w["key"].split("/")[0] for w in load(folder / "manifest.json")["windows"]}


def initialize(out):
    b, w, a, q, r = [
        Path(Path("calibration", f"{x}.txt").read_text().strip())
        for x in ["blind", "weighted", "adaptive", "budget", "risk"]
    ]
    check(b)
    check(w)
    calibration = Path("runs/eviction-b2YFin/paired")
    if len(roots(b) | roots(w)) != 72 or (roots(b) | roots(w)) & roots(calibration):
        raise ValueError("non-disjoint split")
    if load(b / "81920/settings.json") != load(w / "81920/settings.json"):
        raise ValueError("hardware setup mismatch")
    extra = [30001 + 3 * i for i in range(5)]
    groups = {
        "short": [
            r,
            q,
            *[a / str(i) for i in load(a / "seeds.json")],
            *[out / str(i) for i in extra],
        ],
        "long": [w / str(i) for i in load(w / "plan.json")["seeds"]],
    }
    trials = ["A7", "B7", "B8", "A8", "A9", "B9"]
    for k, src in [("short", b), ("long", w)]:
        path = out / k
        path.mkdir()
        save(
            path / "plan.json",
            {"source": str(src), "validation": trials, "capacity": 81920},
        )
    for i in extra:
        path = out / str(i)
        path.mkdir()
        save(
            path / "plan.json",
            {
                "source": str(b),
                "workers": [i, i + 1, i + 2],
                "draws": 3,
                "capacity": 81920,
                "target": 0.9,
            },
        )
        shutil.copyfile(r / "profile.json", path / "profile.json")
    for k, items in groups.items():
        if len(items) != 10 or any(
            digest(p / "profile.json") != digest(r / "profile.json") for p in items
        ):
            raise ValueError(k)
    seeds = [
        s
        for items in groups.values()
        for path in items
        for s in load(path / "plan.json")["workers"]
    ]
    if len(set(seeds)) != 60:
        raise ValueError("overlapping simulator seeds")
    save(
        out / "design.json",
        {
            "groups": {k: list(map(str, v)) for k, v in groups.items()},
            "new_seeds": extra,
            "old_reference": [str(r), str(q)],
            "long_reference": str(w),
            "dev_gpu": {"short": str(r), "long": str(w)},
            "split": "fit on the other workload only. Fresh GPU scoring after sealing.",
            "budget": "first three complete paired trajectories per group",
            "strict": "MAE < 0.8 pp and overall and volatile coverage both >=0.90 per seed group",
            "volatile": "previously frozen variable waves (positive span from 24 short and 12 long draws)",
            "speed": "elapsed from first flush to last event, plus feature extraction and prediction vs prior fixed 12",
        },
    )
    print(out, flush=True)


if __name__ == "__main__":
    initialize(Path(sys.argv[1]))
