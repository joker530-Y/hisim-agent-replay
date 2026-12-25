"""Estimate scheduler step time without reading pressure labels."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def phase(shape):
    return "decode" if all(x == 1 for x, _ in shape) else "prefill"


def samples(events, ids):
    last = None
    for line in events:
        event = json.loads(line)
        if event["event"] != "step":
            continue
        active = set(event["rids"])
        if last and active <= ids and active.intersection(last["rids"]):
            yield sorted(last["shape"]), event["start"] - last["start"]
        last = event if active <= ids else None


def fit(folder, examples):
    training = load(folder / "training.json")
    ids = {rid for burst in training for rid in burst["ids"]}
    if len(ids) != 24 or len(training) != 12:
        raise ValueError("incomplete synthetic data")
    bins = defaultdict(list)
    with (folder / "gpu.events").open() as stream:
        for shape, dt in samples(stream, ids):
            # Pool nearby decode contexts. Preserve real shapes for replay KNN.
            key = (
                phase(shape),
                len(shape),
                sum(x for x, _ in shape),
                sum(y for _, y in shape) // 4096,
            )
            bins[key].append((shape, dt))
    measured = {}
    stats = []
    for key, rows in sorted(bins.items()):
        dt = median(v for _, v in rows)
        for shape, _ in rows:
            measured[json.dumps(shape)] = dt
        stats.append({"bucket": key, "count": len(rows), "seconds": dt})
    if {r["bucket"][1] for r in stats if r["bucket"][0] == "decode"} != {1, 2, 3, 4}:
        raise ValueError("missing decode batches")
    save(folder / "bins.json", stats)
    config = load(examples / "sim_configs/replay.json")
    original = load(examples / "assets/replay_table.json")
    for mode in ("prefill", "decode", "full"):
        table = {}
        for source, new in [(original, False), (measured, True)]:
            for k, v in source.items():
                if new == (mode == "full" or phase(json.loads(k)) == mode):
                    table[k] = v
        path = folder.resolve() / (mode + "-table.json")
        save(path, table)
        config["predictor"]["database_path"] = str(path)
        save(folder / (mode + ".json"), config)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]))
