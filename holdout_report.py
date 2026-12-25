"""Verify the frozen matrix, measure per-wave errors, and audit cache counters."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

from audit4060 import audit
from fit4060 import load, save
from holdout import EXCLUDE, REV
from holdout_run import schedule
from stress import compare, count

CAPS = (49152, 81920, 114688)


def metrics(rows):
    err = [r["error_pp"] for r in rows]
    request = [r["weighted_request_error_pp"] for r in rows]
    total = sum(r["total"] for r in rows)
    return {
        "batches": len(rows),
        "requests": sum(r["requests"] for r in rows),
        "mean_pp": mean(err),
        "worst_pp": max(err),
        "ge1": sum(v >= 1 for v in err),
        "request_mean_pp": mean(request),
        "mismatches": sum(len(r["differences"]) for r in rows),
        "gpu_pct": 100 * sum(r["gpu_hits"] for r in rows) / total,
        "sim_pct": 100 * sum(r["sim_hits"] for r in rows) / total,
        "evict_batches": sum(r["gpu_evicted"] > 0 for r in rows),
    }


def verify(folder, manifest, reference, timeline, *, backend="sim", limit=None):
    cap = int(folder.name)
    trials = schedule()[:limit]
    cfg = load(folder / "settings.json")
    if cfg["max_total_num_tokens"] != cap or cfg["schedule"] != [
        list(w) for w in trials
    ]:
        raise ValueError("settings differ")
    events = {}
    for k in [backend, "gpu"]:
        trace = list(map(json.loads, (folder / f"{k}.events").read_text().splitlines()))
        events[k] = trace
        if [e["after"] for e in trace if e["event"] == "flush"] != [0] * sum(
            x[2] for x in trials
        ):
            raise ValueError("unexpected cache reset")
    results = []
    previous = {}
    for j, (kind, group, cold) in enumerate(trials):
        paired = []
        for k in [backend, "gpu"]:
            data = load(folder / f"{j}-{k}.json")
            # The counter series is created lazily on the first eviction.
            # Only infer zero when both snapshots are empty. audit() below
            # independently requires the tree trace to confirm that zero.
            if data["evicted"] is None and not data["before"] and not data["after"]:
                data["evicted"] = 0
            rows = data["rows"]
            if not cold and count(data["before"]) != previous[k]:
                raise ValueError("counter discontinuity")
            previous[k] = count(data["after"])
            expected = [
                (w["key"], i + 1, p, o)
                for w in manifest["windows"][4 * group : 4 * group + 4]
                for i, (p, o) in enumerate(zip(w["inputs"], w["outputs"], strict=True))
            ]
            if expected != [
                (r["session"], r["turn"], r["prompt"], r["output"]) for r in rows
            ]:
                raise ValueError("manifest mismatch")
            digest = [(r["digest"], r["gap"]) for r in rows]
            if digest != reference.setdefault(group, digest):
                raise ValueError("different inputs between capacities")
            ids = {r["rid"] for r in rows}
            arrived = [
                e["t"] for e in events[k] if e["event"] == "arrival" and e["rid"] in ids
            ]
            if len(arrived) != len(rows) or sum(
                e["event"] == "flush" and e["t"] < min(arrived) for e in events[k]
            ) != sum(s[2] for s in schedule()[: j + 1]):
                raise ValueError("unexpected flush position or missing requests")
            for e in audit(data, events[k]):
                timeline.append(dict(capacity=cap, wave=j, kind=kind, backend=k, **e))
            paired.append(data)
        result = compare(*paired)
        results.append(dict(capacity=cap, wave=j, kind=kind, group=group, **result))
    return results


def report(out, caps=CAPS, backend="sim"):
    for line in (out / "hashes").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        if hashlib.sha256((out / Path(path).name).read_bytes()).hexdigest() != digest:
            raise ValueError("frozen input modified")
    manifest = load(out / "manifest.json")
    roots = {w["key"].split("/")[0] for w in manifest["windows"]}
    if (
        manifest["revision"] != REV
        or len(roots) != 32
        or any(k[:8] in EXCLUDE for k in roots)
    ):
        raise ValueError("incorrect split")
    reference = {}
    timeline = []
    records = []
    for cap in caps:
        records.extend(
            verify(out / str(cap), manifest, reference, timeline, backend=backend)
        )
    summaries = {}
    for cap in [*caps, "all"]:
        rows = [r for r in records if cap == "all" or r["capacity"] == cap]
        for label, kinds in {
            "unique": ["initial", "stream"],
            "continuous": ["stream"],
            "cold": ["cold", "initial"],
            "hot": ["hot"],
            "all": ["cold", "initial", "stream", "hot"],
        }.items():
            stats = metrics([r for r in rows if r["kind"] in kinds])
            summaries[f"{cap}-{label}"] = stats
            print(
                cap,
                label,
                *(
                    round(stats[key], 3)
                    for key in [
                        "mean_pp",
                        "request_mean_pp",
                        "worst_pp",
                        "ge1",
                        "batches",
                    ]
                ),
            )
    if tuple(caps) == CAPS:
        prefix = "" if backend == "sim" else backend + "-"
        save(out / (prefix + "summary.json"), {"metrics": summaries, "waves": records})
        for name, entries in [
            ("timeline", timeline),
            (
                "waves",
                [{k: v for k, v in r.items() if k != "differences"} for r in records],
            ),
        ]:
            with (out / f"{prefix}{name}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(entries[0]))
                writer.writeheader()
                writer.writerows(entries)
    return summaries


if __name__ == "__main__":
    report(Path(sys.argv[1]))
    if (Path(sys.argv[1]) / "step-model.json").exists():
        report(Path(sys.argv[1]), backend="control")
