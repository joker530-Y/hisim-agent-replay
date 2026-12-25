"""Check a completed HiSim run against the pinned source, optionally a second run."""

import argparse
import json
import math
from pathlib import Path

from weka_data import select


def check(path):
    summary = json.loads((path / "summary.json").read_bytes())
    trace = select(summary["session_id"])
    rows = [
        json.loads(line) for line in (path / "turns.jsonl").read_bytes().splitlines()
    ]
    original = trace["requests"]
    if summary["turns"] != len(original) or len({r["rid"] for r in rows}) != len(
        original
    ):
        raise ValueError("missing or repeated turn")
    prev = None
    for n, (r, req) in enumerate(zip(rows, original, strict=True)):
        for key in ("in", "out", "t", "api_time", "model", "type"):
            if r[key] != req[key]:
                raise ValueError((n, key))
        if r["turn_id"] != n or r["session_id"] != trace["id"]:
            raise ValueError(n)
        gap = req["t"] - summary.get("origin_s", 0) if prev is None else req["t"] - prev["t"] - prev["api_time"]
        due = gap if prev is None else rows[n - 1]["sim_end_s"] + gap
        if not math.isclose(due, r["sim_start_s"], abs_tol=1e-6):
            raise ValueError((n, "invalid dependency"))
        if (
            not r["sim_end_s"] > r["sim_start_s"]
            or not 0 <= r["cached_tokens"] <= req["in"]
        ):
            raise ValueError((n, "invalid result"))
        prev = req
    for dst, src in [
        ("input_tokens", "in"),
        ("output_tokens", "out"),
        ("cached_tokens", "cached_tokens"),
    ]:
        if summary[dst] != sum(r[src] for r in rows):
            raise ValueError(dst)
    if summary["hit_ratio"] != summary["cached_tokens"] / summary["input_tokens"]:
        raise ValueError("hit_ratio")
    print(path, len(rows), "turns verified")
    return [(r["input_digest"], r["cached_tokens"]) for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="+")
    runs = [check(p) for p in parser.parse_args().run]
    if any(r != runs[0] for r in runs):
        raise ValueError("inputs or cache hits differ")
    if len(runs) > 1:
        print("All input digests and cache hit counts agree.")
