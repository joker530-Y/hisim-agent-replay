"""Score sealed natural predictions and audit repeated GPU measurements."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from blind_report import csv_write
from branch_capture import checked
from fit4060 import load, save
from joint_model import LOSS, graph, trace
from ordered_trial import validate_grid, verify_files, workdir
from tail_model import observe
from tail_score import metrics, summarize


def floor_pp(hits, n):
    """Minimum in-sample MAE achievable with one fixed hit count per cell."""
    center = median(hits)
    return 100 * mean(abs(v - center) for v in hits) / n


def summary(rows):
    out = summarize(rows)
    out["floor"] = mean(r["floor"] for r in rows)
    out["excess"] = out["mae"] - out["floor"]
    out["below"] = sum(r["actual"] < r["lo"] for r in rows)
    out["above"] = sum(r["actual"] > r["hi"] for r in rows)
    out["samples"] = mean(r["samples"] for r in rows)
    for key in ["seconds", "wall"]:
        out[key] = sum(r[key] for r in rows if r["rep"] == 1)
    return out


def events(pred, target, observed, buckets):
    states = target["states"]
    for k, r in states.items():
        last = states.get(r["prev"])
        group = ("lost" if last["drop"] else "retained") if last else "initial"
        y = r["drop"]
        cut = int(observed[k]["loss"] >= LOSS)
        values = {"drop": y, "cut": cut, "both": y * cut}
        for name in ("raw", "chain", "prob"):
            p = pred[name][k]
            if not 0 <= p <= 1:
                raise ValueError("bad probability")
            values[name] = p
            values[name + "_brier"] = (p - y) ** 2
            values[name + "_cut_brier"] = (p - cut) ** 2
        for label in (group, "all"):
            buckets[label].append(values)


def score(root):
    verify_files(load(root / "capture.json"))
    verify_files(load(root / "forecast.seal"))
    for dev in ("sim", "gpu"):
        validate_grid(root, dev)
    m = load(root / "protocol.json")
    pred = load(root / "predictions.json")
    primary = load(root / "locked.json")["primary"]
    nodes = {t: load(root / (t + ".json")) for t in m["tags"]}
    pairs = []
    cells = []
    probs = []
    for t, p, c in m["cases"]:
        ident = {"tag": t, "policy": p, "cap": c}
        o = pred[f"{t}-{p}-{c}"]
        n = o["n"]
        links = graph(nodes[t])
        cfg = None
        actual = []
        buckets = defaultdict(list)
        for dev, count in [
            ("sim", max(5, o["adaptive_n"])),
            ("gpu", m["gpu"]["natural"]),
        ]:
            for i in range(1, count + 1):
                w = workdir(root, dev, "natural", i, t, p, c)
                settings = load(w / "settings.json")
                device = settings.pop("device")
                if cfg is None:
                    cfg = settings
                if cfg != settings or device != ("cpu" if dev == "sim" else "cuda"):
                    raise ValueError("settings drift")
                if dev == "sim" and checked(w) != o["files"][str(w.relative_to(root))]:
                    raise ValueError("changed sample")
                row = trace(w, links, c, device)
                if row["inputs"] != o["inputs"] or row["n"] != n:
                    raise ValueError("inputs drift")
                if dev == "gpu":
                    actual.append(row["total"])
                    events(o, row, observe(w, dev, nodes[t]), buckets)
        floor = floor_pp(actual, n)
        for group, values in buckets.items():
            probs.append(
                {
                    **ident,
                    "prev": group,
                    "count": len(values),
                    **{k: mean(v[k] for v in values) for k in values[0]},
                }
            )
        for method, record in o["methods"].items():
            rows = [
                {
                    **ident,
                    "rep": i,
                    "method": method,
                    "floor": floor,
                    "samples": record["count"],
                    "seconds": record["seconds"],
                    "wall": record["wall"],
                    **metrics(record["interval"], y, n),
                }
                for i, y in enumerate(actual, 1)
            ]
            pairs.extend(rows)
            cells.append({**ident, "method": method, **summary(rows)})
    result = {}
    for field in ("method", "tag", "cap", "policy"):
        selected = [r for r in pairs if field == "method" or r["method"] == primary]
        result[field] = {
            k: summary([r for r in selected if r[field] == k])
            for k in sorted({r[field] for r in selected})
        }
    for name, rows in [("pairs", pairs), ("cells", cells), ("events", probs)]:
        csv_write(root / f"joint-{name}.csv", rows)
    save(root / "summary.json", result)
    print(result["method"][primary], flush=True)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
