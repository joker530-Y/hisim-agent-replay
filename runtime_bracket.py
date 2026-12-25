"""Exploratory clock uncertainty envelope for an independent follow-up."""

import json
import os
from pathlib import Path


def scale(value, role):
    if role not in (-1, 0, 1):
        raise ValueError(role)
    # Shrink toward the independent reference and span both clock estimates.
    middle = (1.0 + value) / 2
    radius = max(0.05, abs(value - 1))
    return min(1.25, max(0.78, middle + role * radius))


def activate(module):
    import single_clock

    path = Path(os.environ["SERVICE_PROFILE"]).parent
    seed = int(os.environ["MC_SEED"])
    role = json.loads((path / "plan.json").read_text())["workers"].index(seed) - 1
    base = single_clock.ratio

    def bracket(state, shape, decode):
        value = base(state, shape, decode)
        return scale(value, role) if decode else value

    single_clock.ratio = bracket
    single_clock.activate(module)
    print("Bracket role", seed, role, flush=True)
