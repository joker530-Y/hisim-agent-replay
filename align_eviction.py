"""Find first structural divergences without comparing arbitrary node or request IDs."""

import json
import sys
from itertools import zip_longest
from pathlib import Path

from fit4060 import load, save
from stress import compare


def streams(events, rows):
    names = {r["rid"]: [r["session"][:8], r["turn"]] for r in rows}
    start = next(
        i for i, e in enumerate(events) if e["event"] == "arrival" and e["rid"] in names
    )
    zero = events[start]["t"]
    result = {
        k: []
        for k in [
            "arrival",
            "touch",
            "match",
            "evict",
            "step",
            "refresh",
            "lock",
            "ordered",
        ]
    }
    step = 0
    for e in events[start:]:
        kind = e["event"]
        if kind == "flush" or (kind == "arrival" and e["rid"] not in names):
            break
        if kind == "arrival":
            value = names[e["rid"]]
        elif kind == "step":
            step += 1
            value = [
                [names[r], shape]
                for r, shape in zip(e["rids"], e["shape"], strict=True)
            ]
            if "refresh" in e:
                result["refresh"].append([step, round(e["t"] - zero, 6), e["refresh"]])
        elif kind == "match":
            if not e["rid"]:
                kind = "touch"
            value = [names.get(e["rid"]), e["tag"], e["requested"], e["hit"]]
        elif kind in ["lock", "unlock", "evict"]:
            value = [kind, e["tag"], e["depth"], e["size"], e["locks"]]
            if kind == "unlock":
                kind = "lock"
        else:
            continue
        result[kind].append([step, round(e["t"] - zero, 6), value])
        result["ordered"].append([step, round(e["t"] - zero, 6), [kind, value]])
    if len(result["arrival"]) != len(rows):
        raise ValueError("missing arrival")
    return result


def first(left, right, position=False):
    for i, (a, b) in enumerate(zip_longest(left, right), 1):
        if a is None or b is None or a[2] != b[2] or (position and a[0] != b[0]):
            return {"ordinal": i, "gpu": a, "sim": b}
    return None


def align(folder, backend="sim"):
    scores = load(
        folder / ("results.json" if backend == "sim" else "control-results.json")
    )
    traces = {
        k: list(map(json.loads, (folder / f"{k}.events").read_text().splitlines()))
        for k in ["gpu", backend]
    }
    results = []
    for j, s in enumerate(scores):
        data = {k: load(folder / f"{j}-{k}.json") for k in traces}
        score = compare(data[backend], data["gpu"])
        if score["error_pp"] != s["error_pp"]:
            raise ValueError(s)
        g, h = [streams(events, data[k]["rows"]) for k, events in traces.items()]
        for key, stream in (("gpu", g), (backend, h)):
            field = "gpu_evicted" if key == "gpu" else "sim_evicted"
            if score[field] is None:
                if data[key]["before"] or data[key]["after"] or stream["evict"]:
                    raise ValueError("missing counter with evidence of eviction")
                score[field] = 0
        diffs = {k: first(g[k], h[k], True) for k in g}
        diffs["victim"] = first(g["evict"], h["evict"])
        diffs["admitted"] = first(g["match"], h["match"])
        diffs["touch_order"] = first(g["touch"], h["touch"])
        results.append({"batch": j + 1, "first": diffs, **score})
        print(
            folder.name,
            j + 1,
            round(score["error_pp"], 3),
            *[f"{k}={v['ordinal']}" for k, v in diffs.items() if v],
        )
    return results


if __name__ == "__main__":
    save(Path(sys.argv[1]), {p.name: align(p) for p in map(Path, sys.argv[2:])})
