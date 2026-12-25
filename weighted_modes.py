"""Frozen simulator-only prediction and uncertainty allocation in percentage points."""

from collections import defaultdict
from math import sqrt
from statistics import mean, median

from adaptive import peaks

TARGET = 0.8


def states(columns, repeat=False):
    """Empirical states, Jeffreys pseudocounts and a reuse prior for coupled peaks."""
    cells = defaultdict(list)
    for i, label in enumerate(zip(*(peaks(x) for x in columns), strict=True)):
        cells[label].append(i)
    components = []
    for ids in cells.values():
        centers = [median(x[i] for i in ids) for x in columns]
        # Use positive warm reuse as relative evidence only for joint switches.
        gain = max(1.0, centers[-1] - centers[0]) if repeat else 1.0
        components.append((len(ids), centers, (len(ids) + 0.5) * gain))
    norm = sum(w for _, _, w in components)
    return [(n, v, w / norm) for n, v, w in components]


def uncertainty(samples):
    """Sum of posterior variances of column means, including within-state spread."""
    costs = []
    for key in samples[0]:
        x = [row[key] for row in samples]
        mixture = states([x])
        mu = sum(p * v[0] for _, v, p in mixture)
        between = sum(p * (v[0] - mu) ** 2 for _, v, p in mixture)
        within = mean(min((y - v[0]) ** 2 for _, v, _ in mixture) for y in x)
        costs.append((between + within) / len(samples))
    return sqrt(sum(costs))


def schedule(pilot):
    if set(pilot) != {"A", "B"} or any(len(x) != 3 for x in pilot.values()):
        raise ValueError("three pilots per order required")
    u = {k: uncertainty(s) for k, s in pilot.items()}
    first, second = sorted(u, key=lambda k: (-u[k], k))
    if u[first] <= TARGET:
        return []
    # A sentinel on the lower-risk order can discover an unseen state.
    return [first + "04", first + "05", second + "04"]


def forecast(samples, groups, margin=0.0):
    """Intervals retain all observed states. Add an optional transfer residual."""
    order = next(iter(samples[0])).split("-")[0]
    keys = [f"{order}-{j + 1}" for j in range(len(groups))]
    columns = {k: [s[k] for s in samples] for k in keys}
    result = {}
    diagnostic = []
    j = 0
    while j < len(keys):
        pair = (
            j + 1 < len(keys)
            and groups[j] == groups[j + 1]
            and all(max(peaks(columns[k])) for k in keys[j : j + 2])
        )
        names = keys[j : j + 1 + int(pair)]
        mixture = states([columns[k] for k in names], pair)
        if len(mixture) > 1:
            diagnostic.append({"keys": names, "states": mixture})
        for t, k in enumerate(names):
            values = columns[k]
            point = sum(p * v[t] for _, v, p in mixture)
            result[k] = {
                "point": point,
                "lower": max(0, min(values) - margin),
                "upper": min(100, max(values) + margin),
            }
        j += len(names)
    return result, diagnostic
