"""Offline estimation using disjoint high-pressure development traces only."""

import sys
from pathlib import Path

from branch_capture import checked
from fit4060 import load, save
from joint_model import graph, trace
from ordered_trial import workdir
from prop_events import decorate


def extract(folder, sources):
    data = {}
    ids = []
    for src in sources:
        m = load(src / "protocol.json")
        ids.extend(k for group in m["tags"].values() for k in group)
        seals = {key: load(src / (key + ".seal")) for key in ("sim", "gpu")}
        for t in m["tags"]:
            links = graph(load(src / (t + ".json")))
            for tag, p, c in m["cases"]:
                if t != tag or c != 49152:
                    continue
                case = {"tag": t, "policy": p, "roots": m["tags"][t]}
                for key, limit in [("sim", 5), ("gpu", 10)]:
                    rows = []
                    for rep in range(1, limit + 1):
                        w = workdir(src, key, "natural", rep, t, p, c)
                        if checked(w) != seals[key][str(w.relative_to(src))]:
                            raise ValueError("development drift")
                        r = (
                            decorate(w, links, p)
                            if key == "sim"
                            else trace(w, links, c, "cuda")
                        )
                        if rep == 1 and key == "sim":
                            inputs = r["inputs"]
                        if r.pop("inputs") != inputs:
                            raise ValueError("development input mismatch")
                        rows.append(r)
                    case[key] = rows
                data[t + "-" + p] = case
            print("extracted", t, flush=True)
    if len(set(ids)) != len(ids) or len(data) != 40:
        raise ValueError("training grid")
    save(folder / "development.json", {"ids": ids, "data": data})


if __name__ == "__main__":
    folder, *sources = map(Path, sys.argv[1:])
    extract(folder, sources)
