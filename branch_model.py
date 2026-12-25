"""Victim-order and cross-batch risk estimation from CPU events only."""

from itertools import combinations, groupby
from statistics import mean

ARMS = ("baseline", "central", "order", "carry", "adaptive")


def history(events, batches):
    """Preserve last observed cut per leading-token namespace until a new write.

    The cut is a depth on a single path, not a global byte count. It is stale
    once the same namespace executes another write. Reuse and tag histories
    persist over wave boundaries, without comparing process-local node IDs.
    """
    index = {r["rid"]: j for j, (batch, _) in enumerate(batches) for r in batch["rows"]}
    states = [
        {"victims": [], "carry": {}, "cuts": {}, "rows": [], "input": 0}
        for _ in batches
    ]
    current = -1
    cuts = {}
    seen = set()
    first = {}
    match = {}
    frozen = {}
    tags = {}
    for e in events:
        kind = e["event"]
        if kind == "arrival":
            j = index[e["rid"]]
            if j != current:
                if j != current + 1:
                    raise ValueError("nonsequential wave")
                current = j
                states[j]["carry"] = dict(cuts)
            first[e["rid"]] = e
        elif kind == "match" and e["rid"] and e["rid"] not in frozen:
            match[e["rid"]] = e
            tags[e["rid"]] = e["tag"]
        elif kind == "step":
            for rid in e["rids"]:
                if rid not in frozen:
                    t = tags[rid]
                    frozen[rid] = {
                        "tag": t,
                        "reused": t in seen,
                        "cut": cuts.get(t),
                        "arr_phase": first[rid]["refresh"] % 32,
                        "refresh_steps": e["refresh"] - first[rid]["refresh"],
                        "wait_ms": 1000 * (e["t"] - first[rid]["t"]),
                        "hit": match[rid]["hit"],
                    }
                    seen.add(t)
                cuts.pop(tags[rid], None)
        elif kind == "evict":
            if e["locks"] or current < 0:
                raise ValueError("invalid victim")
            depth = e["depth"] - e["size"]
            cuts[e["tag"]] = depth
            states[current]["victims"].append((e["tag"], depth, e["size"]))
            states[current]["cuts"][e["tag"]] = depth
    for state, (batch, _) in zip(states, batches, strict=True):
        for r in batch["rows"]:
            obs = frozen[r["rid"]]
            if obs["hit"] != r["hits"]:
                raise ValueError("hit mismatch")
            state["rows"].append(
                {
                    **obs,
                    "session": r["session"],
                    "turn": r["turn"],
                    "digest": r["digest"],
                }
            )
            state["input"] += r["prompt"]
    return states


def order_key(wave):
    # Keep consecutive chunk cuts on the same victim together. If it occurs
    # again later, retain the new eviction episode.
    return [
        (t, min(x[1] for x in g) // 2048)
        for t, g in groupby(wave["victims"], key=lambda x: x[0])
    ]


def distance(a, b):
    # Edit distance between ordered victim episodes with a smaller penalty
    # for a different retained depth on the same prefix.
    if not (a or b):
        return 0.0
    row = list(range(len(b) + 1))
    for i, (ta, da) in enumerate(a, 1):
        nxt = [i]
        for j, (tb, db) in enumerate(b, 1):
            cost = 1.0 if ta != tb else min(0.5, abs(da - db) / 4)
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + cost))
        row = nxt
    return row[-1] / max(len(a), len(b))


def medoid(keys):
    # Pick a physically attainable branch instead of splicing the front
    # and back halves of two incompatible eviction sequences.
    cost = dict.fromkeys(keys, 0.0)
    for a, b in combinations(keys, 2):
        delta = distance(keys[a], keys[b])
        cost[a] += delta
        cost[b] += delta
    return min(cost, key=lambda k: (cost[k], k != "central", k)), cost


def forecast(traces):
    baseline = traces["base"]
    if set(traces) not in ({"base"}, {"base", "central", "slow"}):
        raise ValueError("incomplete scenario set")
    if any(len(x) != len(baseline) for x in traces.values()):
        raise ValueError("different wave counts")
    result = []
    for j, b in enumerate(baseline):
        waves = {k: v[j] for k, v in traces.items()}
        keys = {k: order_key(w) for k, w in waves.items()}
        winner, cost = medoid(keys)
        rows = []
        for cases in zip(*(w["rows"] for w in waves.values()), strict=True):
            if (
                len({(r["session"], r["turn"], r["tag"], r["digest"]) for r in cases})
                != 1
            ):
                raise ValueError("incompatible branches")
            states = dict(zip(waves, cases, strict=True))
            row = states["base"]
            t = row["tag"]
            hits = {k: x["hit"] for k, x in states.items()}
            previous = {k: v["carry"].get(t) for k, v in waves.items()}
            carry_risk = row["reused"] and len(set(previous.values())) > 1
            partial = len(set(hits.values())) > 1
            cut_risk = len({x["cut"] for x in cases}) > 1
            lo, hi = min(hits.values()), max(hits.values())
            mid = (lo + hi) / 2
            pred = {
                "baseline": hits["base"],
                "central": hits.get("central", hits["base"]),
                "order": hits[winner],
            }
            # A changed prefix at the start of a repeated wave can affect
            # multiple turns. Keep their common branch ambiguity intact.
            pred["carry"] = mid if carry_risk else pred["order"]
            if carry_risk and partial:
                mode = "cross-wave"
                point = mid
            elif partial and cut_risk:
                mode = "within-wave"
                point = mean(hits.values())
            elif partial:
                mode = "order"
                point = pred["order"]
            else:
                mode = "stable"
                point = lo
            pred["adaptive"] = point
            rows.append(
                {
                    "session": row["session"],
                    "turn": row["turn"],
                    "digest": row["digest"],
                    "tag": t,
                    "mode": mode,
                    "hits": hits,
                    "entry_cuts": previous,
                    "pred": pred,
                }
            )
        result.append(
            {
                "wave": j + 1,
                "input": b["input"],
                "order_branch": winner,
                "distance": cost,
                "episodes": keys[winner],
                "rows": rows,
                "totals": {k: sum(r["pred"][k] for r in rows) for k in ARMS},
            }
        )
    return result
