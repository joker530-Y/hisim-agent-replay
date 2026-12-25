"""Exploratory three-draw subagging on repeated, multimodal group pairs."""

from itertools import combinations
from statistics import mean

from adaptive import forecast, peaks


def aggregate(samples, groups):
    full, log = forecast(samples, groups)
    if len(samples) <= 3:
        return full, log
    keys = list(full)
    affected = set()
    for j in range(1, len(groups)):
        pair = keys[j - 1 : j + 1]
        if groups[j] == groups[j - 1] and all(
            max(peaks([row[k] for row in samples])) for k in pair
        ):
            affected.update(pair)
    if affected:
        triples = [forecast(subset, groups)[0] for subset in combinations(samples, 3)]
        for k in sorted(affected):
            estimates = [t[k]["point"] for t in triples]
            log.append({"key": k, "triplet_points": estimates})
            full[k]["point"] = mean(estimates)
    return full, log
