"""Prepare disjoint workloads and calibrate time using development step intervals."""

import functools
import itertools
import operator
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

from blind_report import trace_windows
from blind_trial import CAPS, digest
from calibration.step_cost import predict
from complex_replay import compile_weka
from complex_trial import check_grid, seal, verify
from fetch_weka import ROOT, SHA
from fetch_weka import digest as file_sha
from fit4060 import load, save
from matrix_trial import POLICIES
from weka_data import dump, select

SETS = {"fork": ["b699b717", "04dba6fe"], "join": ["fe1121fb", "eb48065a"]}


def clock(dev, root):
    model = load(dev / "feedback.json")
    offsets = {}
    for mode in ("sim", "gpu"):
        check_grid(dev, mode)
        samples = defaultdict(list)
        for r, p, c in load(dev / "protocol.json")["schedule"]:
            folder = dev / mode / str(r) / p / str(c)
            (events,) = trace_windows(folder, mode, ["dev"])
            steps = [e for e in events if e["event"] == "step"]
            for a, b in itertools.pairwise(steps):
                shape = a["shape"]
                dec = all(n == 1 for n, _ in shape)
                expected = (
                    predict(model, shape, dec)
                    + model["decode_cost" if dec else "prefill_cost"]
                )
                residual = b["start"] - a["start"] - expected
                if abs(residual) > 0.025:
                    continue
                if dec:
                    key = "d" + str(len(shape))
                else:
                    n = sum(x for x, y in shape)
                    ctx = sum(x * y for x, y in shape) / n
                    key = (
                        "tail"
                        if n <= 512
                        else ("short" if ctx < 8000 else "long")
                        if n == 2048
                        else "mixed"
                    )
                samples[key].append((residual, ctx if not dec else 0))
        offsets[mode] = {
            k: [len(v), median(a for a, b in v), median(b for a, b in v)]
            for k, v in samples.items()
        }

    def shift(k):
        return offsets["gpu"][k][1] - offsets["sim"][k][1]

    lo, hi = [offsets["sim"][k][2] for k in ("short", "long")]
    slope = (shift("long") - shift("short")) / (hi - lo)
    adjusted = dict(
        model,
        base=model["base"] + shift("short") - slope * lo,
        slope=model["slope"] + slope,
        tail=model["tail"] + shift("tail"),
        decode=[x + shift("d" + str(i + 1)) for i, x in enumerate(model["decode"])],
    )
    seal(root / "timing.json", offsets)
    seal(root / "calibrated.json", adjusted)


def prepare(root, dev, tag):
    folder = root / tag
    folder.mkdir(exist_ok=True)
    if (folder / "freeze.json").exists():
        verify(folder)
        return
    protocol = load(dev / "protocol.json")
    if tag == "dev":
        shutil.copyfile(dev / "nodes.json", folder / "nodes.json")
    else:
        protocol["roots"] = SETS[tag]
        nodes = compile_weka(list(map(select, SETS[tag])), **protocol["params"])
        (folder / "nodes.json").write_text(dump(nodes))
    protocol["schedule"] = []
    for rep in range(1, 4):
        jobs = [(rep, p, c) for p in POLICIES for c in CAPS]
        Random(f"visibility/{tag}/{rep}").shuffle(jobs)
        protocol["schedule"] += jobs
    save(folder / "protocol.json", protocol)
    for key in ["commit.txt", "full-table.json"]:
        shutil.copyfile(dev / key, folder / key)
    shutil.copyfile(root / "calibrated.json", folder / "feedback.json")
    cfg = load(dev / "config.json")
    cfg["predictor"]["database_path"] = str(folder / "full-table.json")
    save(folder / "config.json", cfg)
    files = {
        k: v for k, v in load(dev / "freeze.json").items() if not Path(k).is_absolute()
    }
    paths = [
        folder / k
        for k in [
            "commit.txt",
            "config.json",
            "feedback.json",
            "full-table.json",
            "nodes.json",
            "protocol.json",
        ]
    ]
    paths.extend(
        [
            Path("visibility_setup.py"),
            root / "timing.json",
            root / "split.json",
            root / "calibrated.json",
        ]
    )
    seal(folder / "freeze.json", {**files, **{str(f): digest(f) for f in paths}})
    verify(folder)


def setup(root, dev):
    verify(dev)
    if file_sha(ROOT / "traces.jsonl") != SHA:
        raise ValueError("source drift")
    roots = functools.reduce(operator.iadd, SETS.values(), [])
    prior = {
        str(p): digest(p)
        for name in ("manifest.json", "protocol.json")
        for p in Path("runs").rglob(name)
        if root not in p.resolve().parents
    }
    if len(set(roots)) != len(roots) or any(
        any(k in text for k in roots) for text in (Path(p).read_text() for p in prior)
    ):
        raise ValueError("prior trace overlap")
    seal(
        root / "split.json",
        {
            "roots": SETS,
            "development": str(dev),
            "checked": prior,
            "dev_labels": digest(dev / "gpu.json"),
        },
    )
    clock(dev, root)
    for tag in ["dev", *SETS]:
        prepare(root, dev, tag)
    print("prepared", root, flush=True)


if __name__ == "__main__":
    setup(*[Path(x).resolve() for x in sys.argv[1:]])
