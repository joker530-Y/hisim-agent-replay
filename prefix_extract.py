"""Read only the first simulated A+B pair from each worker. Extract prefix evidence."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from blind_trial import check
from budget_predict import trace_times
from fit4060 import load, save
from holdout import plans
from risk_model import reusable_limits
from risk_report import verify

REFRESH = 32
CHUNK = 2048


def metadata(src):
    check(src)
    manifest = load(src / "manifest.json")
    prepared = plans(manifest)
    waves = {}
    for k, groups in manifest["orders"].items():
        limits = reusable_limits(groups, prepared)
        for j, group in enumerate(groups):
            specs = [spec for i in group for spec, _ in prepared[i]]
            waves[f"{k}-{j + 1}"] = {
                "specs": specs,
                "limits": limits[j],
                "total": sum(s["prompt"] for s in specs),
                "repeat": j > 0 and groups[j - 1] == group,
            }
    return waves


def features(rows, limits, events):
    arrivals = {}
    steps = {}
    matches = defaultdict(list)
    evicted = defaultdict(list)
    for e in events:
        if e["event"] == "arrival":
            arrivals[e["rid"]] = e
        elif e["event"] == "step":
            for rid in e["rids"]:
                steps.setdefault(rid, e)
        elif e["event"] == "match":
            matches[e["tag"]].append(e)
        elif e["event"] == "evict":
            evicted[e["tag"]].append(e)
    tags = {e["rid"]: tag for tag, items in matches.items() for e in items if e["rid"]}
    result = []
    for row, limit in zip(rows, limits, strict=True):
        rid = row["rid"]
        hit = row["hits"]
        if not 0 <= hit <= limit:
            raise ValueError("prefix outside physical limit")
        if not limit:
            result.append({"hit": 0})
            continue
        arrival, step = arrivals[rid], steps[rid]
        tag = tags[rid]
        start, end = arrival["t"], step["t"]
        touches = [
            e
            for e in matches[tag]
            if start <= e["t"] < end
            and (e["rid"] == rid or (not e["rid"] and e["requested"] == row["prompt"]))
        ]
        prior = [e for e in evicted[tag] if e["t"] < end]
        last = prior[-1] if prior else None
        touched = [e for e in touches if not e["rid"]]
        result.append(
            {
                "hit": hit,
                "phase": arrival["refresh"] % REFRESH,
                "wait": end - start,
                "calls": step["refresh"] - arrival["refresh"],
                "first": touches[0]["hit"],
                "touches": len(touched),
                "lag": touches[0]["t"] - start,
                "erased": bool(last and last["depth"] == last["size"]),
                "last_drop": last["t"] - start if last else None,
                "lost": sum(e["size"] for e in prior if e["t"] >= start),
                "recent": sum(e["size"] for e in prior if e["t"] >= start - 0.4),
            }
        )
    return result


def pair(folder, trials, waves):
    rows = {}
    events = []
    index = -1

    def finish():
        name = trials[index]
        for j in range(10):
            key = f"{name[0]}-{j + 1}"
            obj = load(folder / name / f"{j}.json")
            rows[key] = features(obj["rows"], waves[key]["limits"], events)

    with (folder / "trace.events").open() as stream:
        for e in map(json.loads, stream):
            if e["event"] == "flush":
                if index >= 0:
                    finish()
                index += 1
                if index == 2:
                    break
                events = []
            elif index >= 0:
                events.append(e)
        else:
            if index != 1:
                raise ValueError("missing flush")
            finish()
    if set(rows) != set(waves):
        raise ValueError("missing waves")
    return rows


def group(folder, waves, source):
    plan = load(folder / "plan.json")
    if Path(plan["source"]) != source:
        raise ValueError("wrong workload")
    workers = plan["workers"]
    starts, ends = [], []
    for i, s in enumerate(workers, 1):
        d = folder / str(s)
        if load(d / "settings.json") != load(source / "81920/settings.json"):
            raise ValueError("invalid cache configuration")
        log = (d / "server.log").read_text()
        if (
            "RTX4060 step model active True" not in log
            or f"Block jitter enabled {s}" not in log
        ):
            raise ValueError("missing service model")
        trials = verify(d, waves)
        if trials[:2] != [f"{k}{i:02}" for k in ("AB" if i % 2 else "BA")]:
            raise ValueError("unexpected pilot IDs")
        ts = trace_times(d / "trace.events", trials)
        starts.append(ts[trials[0]][0])
        ends.append(ts[trials[1]][1])
    now = time.perf_counter()
    draws = [
        pair(folder / str(s), load(folder / str(s) / "done.json")[:2], waves)
        for s in workers
    ]
    return {
        "workers": workers,
        "draws": draws,
        "elapsed": max(ends) - min(starts),
        "extract": time.perf_counter() - now,
    }


def extract(root):
    design = load(root / "design.json")
    for k in ("long", "short"):
        d = root / k
        source = Path(load(d / "plan.json")["source"])
        waves = metadata(source)
        save(d / "waves.json", waves)
        for i, name in enumerate(design["groups"][k]):
            folder = Path(name)
            dst = d / f"features-{i}.json"
            if dst.exists() or (
                folder.parent == root and not (folder / "success").exists()
            ):
                continue
            data = group(folder, waves, source)
            save(dst, data)
            print(
                k,
                i,
                data["workers"],
                round(data["elapsed"], 2),
                round(data["extract"], 2),
                flush=True,
            )


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
