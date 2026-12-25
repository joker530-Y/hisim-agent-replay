"""Scale the frozen HiSim step model from the latest synthetic probe only."""

import json
import os
import time
from pathlib import Path


def ratio(state, shape, decode):
    if decode:
        return state["decode"][min(len(shape), 4) - 1]
    tokens = sum(x for x, _ in shape)
    context = sum(x * y for x, y in shape) / max(1, tokens)
    # Interpolate ratios between the centers of the independent probe bins.
    u = min(2, max(0, context / 8192 - 0.5))
    j = min(int(u), 1)
    v = state["prefill"]
    return v[j] + (v[j + 1] - v[j]) * (u - j)


def activate(module):
    from jitter import BlockNoise, bucket

    raw = module.predict
    seed = int(os.environ["MC_SEED"])
    profile = json.loads(Path(os.environ["SERVICE_PROFILE"]).read_text())
    noise = BlockNoise(profile, seed)
    live = Path(os.environ["RUNTIME_CALIBRATION"])
    state = None
    prev = 0.0

    def estimate(model, shape, decode):
        nonlocal prev, state
        now = time.monotonic()
        # No target requests can run before the calibration barrier.
        if now - prev > 1 or state is None:
            update = json.loads(live.read_text())
            if state is None or update["id"] != state["id"]:
                print("Runtime clock loaded", seed, update["id"], flush=True)
                state = update
        prev = now
        overhead = model["decode_cost" if decode else "prefill_cost"]
        target = raw(model, shape, decode) + overhead
        key = bucket(shape, decode)
        factor = noise.factor(key) / state["noise_mean"].get(key, 1.0)
        return max(
            model["minimum"], target * ratio(state, shape, decode) * factor - overhead
        )

    module.predict = estimate
    print("Block jitter enabled", seed, flush=True)
