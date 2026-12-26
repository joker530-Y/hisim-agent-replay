"""Post-evaluation diagnostics. Neither labels nor reports feed the forecasts."""

import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from fit4060 import load
from joint_model import graph, trace
from ordered_trial import workdir


def diagnostic(row):
    states = row["states"]
    streak = {}
    for k, r in states.items():
        streak[k] = streak.get(r["prev"], 0) + 1 if r["drop"] else 0
    return {
        "rate": 100 * row["total"] / row["n"],
        "lost_pp": 100 * sum(r["loss"] for r in states.values()) / row["n"],
        "drops": sum(r["drop"] for r in states.values()),
        "max_run": max(streak.values(), default=0),
        "repeated": sum(v > 1 for v in streak.values()),
        "overflow": sum(r["phase"] == "overflow" for r in states.values()),
    }


def diagnose(root):
    pred = load(root / "predictions.json")
    m = load(root / "protocol.json")
    rows = []
    for tag in m["tags"]:
        nodes = load(root / (tag + ".json"))
        links = graph(nodes)
        sessions = {n["id"]: n["session"] for n in nodes if "turn" in n}
        pairs = [
            (a, b) for a, b in combinations(links, 2) if sessions[a] != sessions[b]
        ]
        for t, p, c in m["cases"]:
            if tag != t:
                continue
            record = pred[f"{t}-{p}-{c}"]
            count = record["adaptive_n"]
            ranks = []
            for dev, n in (("sim", count), ("gpu", 10)):
                for i in range(1, n + 1):
                    w = workdir(root, dev, "natural", i, t, p, c)
                    r = trace(w, links, c, "cpu" if dev == "sim" else "cuda")
                    rank = {
                        k: j for j, k in enumerate(load(w / "audit.json")["first_step"])
                    }
                    ranks.append(rank)
                    rows.append(
                        {
                            "tag": t,
                            "policy": p,
                            "cap": c,
                            "device": dev,
                            "rep": i,
                            **diagnostic(r),
                        }
                    )
            # Number of cross-session precedence pairs whose majority direction flipped.
            flips = 0
            for a, b in pairs:
                u = mean(rank[a] < rank[b] for rank in ranks[:count])
                v = mean(rank[a] < rank[b] for rank in ranks[count:])
                flips += int((u - 0.5) * (v - 0.5) < 0)
            for row in rows[-len(ranks) :]:
                row["majority_flips"] = flips
                row["cross_pairs"] = len(pairs)
    csv_write(root / "joint-runs.csv", rows)


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]).resolve())
