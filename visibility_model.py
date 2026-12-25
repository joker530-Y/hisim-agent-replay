"""CPU-only forecast from three HiSim runs. All times are relative to each client."""

from collections import defaultdict
from graphlib import TopologicalSorter
from itertools import takewhile
from statistics import median

from blind_report import trace_windows
from calibration.step_cost import predict
from fit4060 import load


def lcp(x, y):
    return sum(1 for _ in takewhile(lambda p: p[0] == p[1], zip(x, y, strict=False)))


def topology(nodes):
    ids = {n["id"]: n["input_ids"] for n in nodes if "input_ids" in n}
    by_session = defaultdict(list)
    edges = {}
    pending = set()
    for n in nodes:
        sid = n["session"]
        if any(a.endswith("-join") and phase == "end" for a, phase in n["wait"]):
            pending.add(sid)
        if n.get("gate"):
            continue
        k = n["id"]
        prev = by_session[sid][-1] if by_session[sid] else None
        edges[k] = {
            "tag": ids[k][0],
            "peers": {},
            "prev": prev,
            "keep": lcp(ids[prev], ids[k]) if prev else 0,
            "resume": sid in pending,
        }
        pending.discard(sid)
        by_session[sid].append(k)
    # Restrict prefix comparisons to same radix subtree, including parent/child.
    tags = defaultdict(list)
    for k, x in ids.items():
        for j in tags[x[0]]:
            shared = lcp(x, ids[j])
            edges[k]["peers"][j] = edges[j]["peers"][k] = shared
        tags[x[0]].append(k)
    return edges


def sample(folder, clock):
    if load(folder / "settings.json")["device"] != "cpu":
        raise ValueError("expected CPU")
    result = load(folder / "result.json")
    rows = {r["id"]: r for r in result["timeline"]}
    names = {r["rid"]: k for k, r in rows.items() if "rid" in r}
    (events,) = trace_windows(folder, "sim", ["trace"])
    # Scheduler and client both use WSL CLOCK_MONOTONIC. Anchor with earliest RPC latency.
    first = min(
        e["t"] - rows[names[e["rid"]]]["start"]
        for e in events
        if e["event"] == "arrival"
    )
    evictions = defaultdict(list)
    last = {}
    first_step = set()
    for k in names.values():
        rows[k]["pieces"] = []
    for i, e in enumerate(events):
        t = e["t"] - first
        if e["event"] == "match" and e["rid"] in names:
            last[names[e["rid"]]] = (t, i)
        if e["event"] == "evict":
            evictions[e["tag"]].append([t, e["depth"], e["depth"] - e["size"]])
        if e["event"] != "step":
            continue
        shape = e["shape"]
        decode = all(x == 1 for x, y in shape)
        cost = (
            predict(clock, shape, decode)
            + clock["decode_cost" if decode else "prefill_cost"]
        )
        for rid, (count, base) in zip(e["rids"], shape, strict=True):
            k = names[rid]
            row = rows[k]
            if k not in first_step:
                row["match"], row["event"] = last[k]
                first_step.add(k)
            if base < row["prompt"]:
                row["pieces"].append(
                    [t, t + cost, base, min(row["prompt"], base + count)]
                )
    if first_step != set(names.values()):
        raise ValueError("incomplete scheduler data")
    return rows, evictions


def propagate(nodes, traces):
    """Max-plus schedule of dependency readiness, admission, service, and return."""
    order = TopologicalSorter({n["id"]: {a for a, b in n["wait"]} for n in nodes})
    by = {n["id"]: n for n in nodes}
    table = {}
    for k in order.static_order():
        n = by[k]
        ready = max((table[a][b] for a, b in n["wait"]), default=0) + n["gap"]
        rows = [t[0][k] for t in traces]
        start = ready + median(r["start"] - r["ready"] for r in rows)
        end = start + median(r["end"] - r["start"] for r in rows)
        table[k] = {"start": start, "end": end}
        if not n.get("gate"):
            table[k]["match"] = start + median(r["match"] - r["start"] for r in rows)
    return table


def progress(pieces, at, chunked=True):
    # Expose completed chunks only. A new scheduler step bounds the previous one.
    visible = pieces[0][2] if pieces else 0
    for i, (_, end, _, depth) in enumerate(pieces):
        if i + 1 < len(pieces):
            end = min(end, pieces[i + 1][0])
        if end > at:
            break
        if chunked or i + 1 == len(pieces):
            visible = depth
    return visible


def project(k, edge, rows, eta, chunked):
    """Move the observation along a live producer's prefill timeline, never past LCP."""
    r = rows[k]
    hit = r["hits"]
    high = base = 0
    producers = []
    for j, shared in edge["peers"].items():
        other = rows[j]
        if (
            other["event"] >= r["event"]
            or other["end"] < r["start"]
            or not other["pieces"]
        ):
            continue
        pieces = other["pieces"]
        if pieces[-1][1] < r["match"] - 0.05:
            continue
        bound = min(shared, r["prompt"] - 1)
        if bound < hit or bound <= pieces[0][2]:
            continue
        producers.append(j)
        # Match at the next scheduling boundary; a producer may publish its
        # previous chunk during that same step's prefix refresh.
        expected = eta[k]["match"] - eta[j]["match"]
        delta = expected - (r["match"] - other["match"])
        at = r["match"] + max(-0.08, min(0.08, delta))
        before = max(
            (d for start, end, b, d in pieces if start < r["match"]), default=0
        )
        base = max(base, min(bound, before))
        high = max(high, min(bound, progress(pieces, at, chunked)))
    if not producers or hit > base or hit < min(edge["keep"], r["prompt"] - 1):
        return hit, producers
    # Reduce only when the active producer can account for the original match.
    if hit < base:
        high = max(high, hit)
    return min(r["prompt"] - 1, max(high, min(edge["keep"], hit))), producers


def survival(k, edge, rows, evicted, eta):
    """Estimate surviving depth at the parent return by following intervening cuts."""
    r = rows[k]
    prev = edge["prev"]
    available = min(edge["keep"], r["prompt"] - 1)
    if not prev or not available:
        return r["hits"], 0, 0
    start = rows[prev]["match"]
    actual = r["match"]
    since = eta[k]["match"] - eta[prev]["match"]
    forecast = start + since
    cutoff = actual + max(-0.25, min(0.25, forecast - actual))
    cuts = [
        (t, a, b)
        for t, a, b in evicted.get(edge["tag"], [])
        if start < t <= actual and b < available
    ]
    # A first-token tag can have several descendants. Accept only a contiguous
    # chain ending exactly at the observed surviving depth.
    depth = r["hits"]
    restored = 0
    for t, a, b in reversed(cuts):
        if t <= cutoff:
            break
        if b == depth and depth < available:
            depth = min(a, available)
            restored += 1
    return depth, forecast - actual, restored


def features(nodes, traces, edges):
    eta = propagate(nodes, traces)
    out = {}
    for k, edge in edges.items():
        scenarios = []
        for rows, evicted in traces:
            r = rows[k]
            chunk, peers = project(k, edge, rows, eta, True)
            atomic, _ = project(k, edge, rows, eta, False)
            survivor, lag, restored = (
                survival(k, edge, rows, evicted, eta)
                if edge["resume"]
                else (r["hits"], 0, 0)
            )
            scenarios.append(
                {
                    "hits": r["hits"],
                    "atomic": atomic,
                    "chunk": chunk,
                    "peers": peers,
                    "survivor": survivor,
                    "lag": lag,
                    "restored": restored,
                    "match": r["match"],
                    "start": r["start"],
                    "digest": r["digest"],
                    "prompt": r["prompt"],
                }
            )
        target = min(edge["keep"], scenarios[0]["prompt"] - 1)
        out[k] = {
            "resume": edge["resume"],
            "previous_prefix": target,
            "eta": eta[k]["start"],
            "match_eta": eta[k]["match"],
            "cases": scenarios,
        }
    return out


def middle(values, weights):
    if len(values) != len(weights) or not values or min(weights) <= 0:
        raise ValueError("weights")
    rest = sum(weights) / 2
    for v, w in sorted(zip(values, weights, strict=True)):
        rest -= w
        if rest <= 0:
            return v
    raise ValueError("invalid weight sum")


def budget(center, scenarios):
    """Distribute the typical group hit total within sampled per-request bounds."""
    diff = round(median(sum(s) for s in scenarios)) - sum(center)
    if not diff:
        return center
    orient = 1 if diff > 0 else -1
    room = [max(orient * (s[i] - v) for s in scenarios) for i, v in enumerate(center)]
    # Largest-remainder rounding keeps the projected group total exact.
    if sum(room) < abs(diff) or min(room) < 0:
        raise ValueError("invalid projection")
    parts = [divmod(n * abs(diff), sum(room)) for n in room]
    extra = abs(diff) - sum(a for a, b in parts)
    add = set(sorted(range(len(parts)), key=lambda i: -parts[i][1])[:extra])
    return tuple(
        v + orient * (parts[i][0] + int(i in add)) for i, v in enumerate(center)
    )


def forecast(
    data,
    *,
    shared=False,
    chunked=False,
    parent=False,
    strength=1.0,
    joint=0.0,
    trust=1.0,
):
    # Group simultaneous siblings, retaining their joint prefix budget.
    parent_id = {k: k for k in data}

    def group(k):
        while parent_id[k] != k:
            k = parent_id[k]
        return k

    if shared:
        for k, d in data.items():
            for x in d["cases"]:
                for j in x["peers"]:
                    parent_id[group(k)] = group(j)
    clusters = defaultdict(list)
    pred = {}
    for k, d in data.items():
        cases = d["cases"]
        weights = [1.0] * len(cases)
        vals = [x["hits"] for x in cases]
        if shared:
            vals = [
                round(
                    (1 - trust) * x["hits"]
                    + trust * x["chunk" if chunked else "atomic"]
                )
                for x in cases
            ]
            clusters[group(k)].append(k)
        if parent and d["resume"]:
            # Prefer realizations close to the predicted parent gap and return time.
            weights = [
                1 / (1 + strength * (abs(x["lag"]) + abs(x["start"] - d["eta"])) / 0.20)
                for x in cases
            ]
            vals = [max(v, x["survivor"]) for v, x in zip(vals, cases, strict=True)]
        target = d["previous_prefix"]
        pred[k] = {
            "hits": middle(vals, weights),
            "values": vals,
            "weights": weights,
            "survival": sum(
                w for w, v in zip(weights, vals, strict=True) if v >= target
            )
            / sum(weights)
            if target and d["resume"]
            else None,
        }
    for keys in clusters.values():
        if len(keys) < 2:
            continue
        scenarios = list(zip(*(pred[k]["values"] for k in keys), strict=True))
        center = tuple(pred[k]["hits"] for k in keys)

        def loss(plan, scenarios=scenarios):
            return sum(
                sum(abs(a - b) for a, b in zip(plan, s, strict=True))
                + joint * abs(sum(plan) - sum(s))
                for s in scenarios
            )

        best = min([budget(center, scenarios), center, *scenarios], key=loss)
        for k, v in zip(keys, best, strict=True):
            pred[k]["hits"] = v
    return pred
