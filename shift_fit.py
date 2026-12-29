"""Cross-fit source residuals. Never use the evaluated workload as a donor."""

import sys
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from fit4060 import load, save
from joint_model import quantile
from prop_fit import examples
from prop_model import fitted, predict
from shift_model import adjust, distribution, transfer


def train(data):
    cases = list(examples(data))
    tags = sorted({c["tag"] for c in cases})
    if len(tags) != 10:
        raise ValueError("expected 10 historical source workloads")
    names = {t: set() for t in tags}
    for c in data["data"].values():
        names[c["tag"]].update(c["roots"])
    if sum(map(len, names.values())) != len(set().union(*names.values())):
        raise ValueError("overlapping roots")

    def table(excluded):
        result = fitted([x for x in cases if x["tag"] not in excluded])
        return {k: result[k] for k in ("full", "tail")}

    donors = {}
    for a, b in combinations([None] + tags, 2):
        tables = table((a, b))
        for target, out in ((a, b), (b, a)):
            if target is None:
                continue
            for x in cases:
                if x["tag"] == target:
                    donors.setdefault((out, target, x["policy"]), []).append(
                        (distribution(x), predict(x, tables), x["targets"])
                    )
    models = {}
    for exclude in [None] + tags:
        bank = []
        for (omit, t, p), records in donors.items():
            if omit != exclude:
                continue
            biases = []
            scales = []
            hist = []
            for h, y, truth in records:
                hist.append(h)
                errors = [(v - y["point"]) / y["scale"] for v in truth]
                biases.append(median(errors))
                scales.append(mean(map(abs, errors)))
            bank.append(
                {
                    "tag": t,
                    "policy": p,
                    "hist": list(map(mean, zip(*hist))),
                    "bias": min(1.5, max(-1.5, median(biases))),
                    "scale": min(3.0, max(0.15, mean(scales) / 0.80)),
                }
            )
        # Permit a signed transfer only where donor cross-validation improves MAE.
        gains = {}
        for p in sorted({b["policy"] for b in bank}):
            samples = []
            for (omit, t, policy), records in donors.items():
                if omit != exclude or policy != p:
                    continue
                peers = [b for b in bank if b["tag"] != t]
                for h, y, truth in records:
                    delta = transfer(h, p, peers)[0]
                    samples.append((y, truth, delta))

            def cost(gain, samples=samples):
                return mean(
                    mean(abs(v - adjust(y, gain * d)) / y["n"] for v in truth)
                    for y, truth, d in samples
                )

            gains[p] = min([0.0, 0.5, -0.5, 1.0, -1.0], key=cost)
        new = []
        unscaled = []
        fixed = []
        for (omit, t, p), records in donors.items():
            if omit != exclude:
                continue
            peers = [b for b in bank if b["tag"] != t]
            for h, y, truth in records:
                delta, factor, _, _ = transfer(h, p, peers)
                point = adjust(y, delta * gains[p])
                for v in truth:
                    new.append(abs(v - point) / (y["scale"] * factor))
                    unscaled.append(abs(v - y["point"]) / y["scale"])
                    fixed.append(abs(v - point) / y["n"])
        retained = [t for t in tags if t != exclude]
        model = {
            "tables": table([exclude]),
            "gains": gains,
            "bank": bank,
            "roots": sorted(set().union(*(names[t] for t in retained))),
            "cal": {
                "q": quantile(new, 0.96),
                "old_q": quantile(unscaled, 0.95),
                "constant": quantile(fixed, 0.95),
            },
        }
        models[exclude or "default"] = model
        print("omitted", exclude, model["cal"], flush=True)
    return models


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    save(folder / "model.json", train(load(folder / "development.json")))
