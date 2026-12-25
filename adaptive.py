"""Label-free budget allocation and joint mode estimation, in percentage points."""

from collections import defaultdict
from statistics import median

from risk_model import interval

TOLERANCE = 1.0


def allocate(pilot):
    """Three workers have one spare trajectory each. Return the dispatch list."""
    risk = {}
    for order, samples in pilot.items():
        if len(samples) != 3:
            raise ValueError("three pilot trajectories required")
        spans = []
        for key in samples[0]:
            x = [s[key] for s in samples]
            spans.append(max(x) - min(x))
        if max(spans) > TOLERANCE:
            risk[order] = max(spans), sum(spans)
    ranked = sorted(risk, key=lambda k: (-risk[k][0], -risk[k][1], k))
    if not ranked:
        return []
    return [ranked[0], ranked[0], *ranked[1:2]]


def schedule(pilot):
    jobs = allocate(pilot)
    return [f"{k}{4 + jobs[:i].count(k):02}" for i, k in enumerate(jobs)]


def peaks(values):
    """A gap larger than twice the error tolerance separates states."""
    labels = {}
    previous = None
    state = 0
    for v in sorted(values):
        if previous is not None and v - previous > 2 * TOLERANCE:
            state += 1
        labels[v] = state
        previous = v
    return [labels[v] for v in values]


def forecast(samples, groups, modes=True):
    """Estimate a single order. Repeated groups have coupled eviction states."""
    result = {}
    columns = {}
    labels = {}
    order = next(iter(samples[0])).split("-")[0]
    for j in range(len(groups)):
        k = f"{order}-{j + 1}"
        values = columns[k] = [s[k] for s in samples]
        lo, hi = interval(values, 0.90)
        result[k] = {"point": median(values), "lower": lo, "upper": hi}
        if modes:
            labels[k] = peaks(values)
    decisions = []
    if modes:
        for j in range(1, len(groups)):
            a, b = f"{order}-{j}", f"{order}-{j + 1}"
            if groups[j - 1] != groups[j] or not max(labels[a]) or not max(labels[b]):
                continue
            states = defaultdict(list)
            for i, pair in enumerate(zip(labels[a], labels[b], strict=True)):
                states[pair].append(i)

            def center(k, ids):
                return median(columns[k][i] for i in ids)

            top = max(map(len, states.values()))
            # Weak warm-cache prior only for competitive joint states.
            contenders = [
                ids
                for ids in states.values()
                if 2 * len(ids) >= top and 3 * len(ids) >= len(samples)
            ]
            if not contenders:
                continue
            chosen = max(
                contenders,
                key=lambda ids: (
                    center(b, ids) - center(a, ids),
                    len(ids),
                    center(b, ids),
                ),
            )
            for k in (a, b):
                result[k]["point"] = center(k, chosen)
            decisions.append(
                {
                    "keys": [a, b],
                    "sizes": sorted(map(len, states.values())),
                    "selected": chosen,
                }
            )
    return result, decisions


def predict(by_order, orders, modes=True):
    predictions, decisions = {}, []
    for k, groups in orders.items():
        points, log = forecast(by_order[k], groups, modes)
        predictions.update(points)
        decisions.extend(log)
    return predictions, decisions
