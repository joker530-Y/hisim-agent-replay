"""Resample bounded blocks of service-time residuals on the simulator only."""

import json
import os
import random
from pathlib import Path
from statistics import quantiles


def bucket(shape, decode):
    if decode:
        return "decode" + str(len(shape))
    if len(shape) == 1 and shape[0][0] == 2048:
        return "full"
    return "tail"


def fit_profile(folder, model):
    from calibration.step_cost import predict
    from fit4060 import load, phase, samples

    ids = {
        row["rid"] for j in range(11) for row in load(folder / f"{j}-gpu.json")["rows"]
    }
    values = {}
    with (folder / "gpu.events").open() as src:
        for shape, elapsed in samples(src, ids):
            decode = phase(shape) == "decode"
            target = (
                predict(model, shape, decode)
                + model["decode_cost" if decode else "prefill_cost"]
            )
            values.setdefault(bucket(shape, decode), []).append(elapsed / target)
    for k, ratios in values.items():
        q = quantiles(ratios, n=100, method="inclusive")
        low = max(0.8, q[0])
        high = min(1.25, q[-1])
        values[k] = [min(high, max(low, x)) for x in ratios]
    return values


class BlockNoise:
    def __init__(self, values, seed):
        self.rng = random.Random(seed)
        self.values = values
        self.buffers = {}

    def factor(self, key):
        if key not in self.values:
            return 1.0
        if not self.buffers.get(key):
            series = self.values[key]
            n = 16 if key.startswith("decode") else (4 if key == "full" else 1)
            start = self.rng.randrange(len(series))
            self.buffers[key] = [
                series[(start + j) % len(series)] for j in reversed(range(n))
            ]
        return self.buffers[key].pop()


def activate(module):
    base = module.predict
    profile = json.loads(Path(os.environ["SERVICE_PROFILE"]).read_text())
    noise = BlockNoise(profile, int(os.environ["MC_SEED"]))

    def perturbed(model, shape, decode):
        overhead = model["decode_cost" if decode else "prefill_cost"]
        target = base(model, shape, decode) + overhead
        return max(
            model["minimum"], target * noise.factor(bucket(shape, decode)) - overhead
        )

    module.predict = perturbed
    print("Block jitter enabled", os.environ["MC_SEED"], flush=True)
