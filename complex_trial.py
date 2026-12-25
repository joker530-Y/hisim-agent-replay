"""Sealed two-stage trial. CPU predictions are locked before reference capture."""

import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from random import Random

from blind_report import trace_windows
from blind_trial import CAPS, digest
from branch_capture import checked, fingerprint, overlay
from complex_replay import check_times, compile_weka, encoded, replay
from fetch_weka import REV, ROOT, SHA
from fetch_weka import digest as file_sha
from fit4060 import load, save
from matrix_score import verify_choices
from matrix_trial import POLICIES, settings
from stress import call, count, counters
from weka_data import dump, select


def seal(path, data):
    if path.exists():
        if load(path) != data:
            raise ValueError(("seal changed", path))
    else:
        tmp = path.with_suffix(".tmp")
        save(tmp, data)
        tmp.replace(path)


def prepare(root, src):
    if (root / "freeze.json").exists():
        raise ValueError("already frozen")
    if file_sha(ROOT / "traces.jsonl") != SHA:
        raise ValueError("bad Weka source")
    subprocess.run(["sha256sum", "-c", "--quiet", src / "base.sha256"], check=True)
    for name in ["commit.txt", "feedback.json", "full-table.json"]:
        shutil.copyfile(src / name, root / name)
    cfg = load(src / "config.json")
    cfg["predictor"]["database_path"] = str(root / "full-table.json")
    save(root / "config.json", cfg)
    protocol = {
        "rev": REV,
        "sha256": SHA,
        "roots": ["d4f0aae9", "4cb074e3"],
        "params": {"width": 13, "output_divisor": 64, "scale": 0.02, "gap_cap": 0.35},
        "policies": POLICIES,
        "limit": 6,
        "schedule": [],
        "repeats": 3,
        "metric": "equal mean of abs hit token delta / input tokens * 100 per matched policy-capacity-repeat; within-cell pairwise spread for each device",
    }
    for rep in range(1, 4):
        batch = [(rep, p, c) for p in POLICIES for c in CAPS]
        Random(20271225 + rep).shuffle(batch)
        protocol["schedule"] += batch
    nodes = compile_weka(list(map(select, protocol["roots"])), **protocol["params"])
    (root / "nodes.json").write_text(dump(nodes))
    save(root / "protocol.json", protocol)
    names = [
        Path(line.split("  ")[1])
        for line in (src / "base.sha256").read_text().splitlines()
        if "  /" not in line
    ]
    paths = (
        names
        + [Path(n) for n in ["complex_replay.py", "complex_trial.py", "fetch_weka.py"]]
        + [
            root / n
            for n in [
                "feedback.json",
                "config.json",
                "full-table.json",
                "nodes.json",
                "protocol.json",
                "commit.txt",
            ]
        ]
    )
    seal(root / "freeze.json", {str(p): digest(p) for p in paths})
    print(root, len(nodes), flush=True)


def verify(root):
    for path, sha in load(root / "freeze.json").items():
        if digest(path) != sha:
            raise ValueError(("frozen file changed", path))


def audit(work, nodes, limit, key, p):
    result = load(work / "result.json")
    if check_times(nodes, result["timeline"], limit) != result["peak"]:
        raise ValueError("peak")
    (events,) = trace_windows(work, key, ["test"])
    stats = verify_choices(events, p)
    removed = [e for e in events if e["event"] == "evict"]
    if (
        any(e["locks"] for e in removed)
        or sum(e["size"] for e in removed) != result["evicted"]
    ):
        raise ValueError("eviction counter or lock")
    arrivals = [e["rid"] for e in events if e["event"] == "arrival"]
    rows = [r for r in result["timeline"] if "rid" in r]
    ids = {r["rid"]: r["id"] for r in rows}
    if len(ids) != len(rows) or sorted(ids) != sorted(arrivals):
        raise ValueError("unpaired RPC")
    last = {}
    first = {}
    for i, e in enumerate(events):
        if e["event"] == "match":
            last[e["rid"]] = e
        if e["event"] == "step":
            for rid in e["rids"]:
                if rid not in first:
                    first[rid] = (i, last[rid])
    data = encoded(nodes)
    if set(ids.values()) != set(data):
        raise ValueError("logical ID mismatch")
    for row in rows:
        i, match = first[row["rid"]]
        if (
            row["digest"] != data[row["id"]][1]
            or row["retractions"]
            or row["hits"] != match["hit"]
        ):
            raise ValueError(("attribution", row, i, match))
    stats.update(
        arrival=[ids[r] for r in arrivals],
        first_step=[ids[r] for r in first],
        max_batch=max(len(e["rids"]) for e in events if e["event"] == "step"),
    )
    return stats


def capture(root, work, nodes, m, key, p, c, ov):
    if (work / "sealed.json").exists():
        return checked(work)
    if work.exists():
        work.rename(Path(tempfile.mkdtemp(dir=root, prefix="incomplete-")) / "fragment")
    work.mkdir(parents=True)
    cpu = key == "sim"
    env = dict(
        os.environ,
        RESET_REFRESH_PHASE="1",
        HISIM_CONFIG=str(root / "config.json"),
        CACHE_EVENTS=str(work / f"{key}.events"),
        TRACE_OVERLAY=str(ov),
    )
    if cpu:
        env.update(STEP_MODEL=str(root / "feedback.json"), CUDA_VISIBLE_DEVICES="")
    else:
        env.pop("STEP_MODEL", None)
    log = work / "server.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    start = time.monotonic()
    print(time.strftime("%T"), work.relative_to(root), "start", flush=True)
    with log.open("w") as stream:
        server = subprocess.Popen(
            [
                "bash",
                "serve-matrix.sh",
                key,
                str(port),
                str(c),
                p,
                json.dumps(POLICIES[p]),
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError(str(log))
                if "server is fired up and ready" in log.read_text():
                    break
                time.sleep(1)
            else:
                raise TimeoutError(str(log))
            info = json.loads(call(port, "server_info"))
            cfg = dict(
                settings(m, p, c),
                device="cpu" if cpu else "cuda",
                random_seed=32,
                dtype="bfloat16",
            )
            if any(info[k] != v for k, v in cfg.items()):
                raise ValueError(
                    [(k, info[k], v) for k, v in cfg.items() if info[k] != v]
                )
            save(work / "settings.json", dict(cfg, model=info["model_path"]))
            if not call(port, "flush_cache?timeout=10", b"{}").startswith(
                b"Cache flushed"
            ):
                raise RuntimeError("reset failed")
            before = counters(port)
            result = replay(nodes, port, m["limit"])
            after = counters(port)
            result.update(
                before=before, after=after, evicted=count(after) - count(before)
            )
            save(work / "result.json", result)
        finally:
            server.terminate()
            server.wait(timeout=180)
    if cpu and "RTX4060 step model active True" not in log.read_text():
        raise ValueError("missing CPU clock")
    stats = audit(work, nodes, m["limit"], key, p)
    stats["seconds"] = time.monotonic() - start
    save(work / "audit.json", stats)
    print(
        time.strftime("%T"),
        work.relative_to(root),
        "ok",
        round(result["elapsed"], 2),
        result["peak"],
        stats["choices"],
        flush=True,
    )
    seal(work / "sealed.json", fingerprint(work))
    return checked(work)


def stage(root, key):
    if key not in ("sim", "gpu"):
        raise ValueError(key)
    verify(root)
    m = load(root / "protocol.json")
    if key == "gpu":
        check_grid(root, "sim")
    ov = overlay(root)
    nodes = load(root / "nodes.json")
    labels = {}
    for rep, p, c in m["schedule"]:
        work = root / key / str(rep) / p / str(c)
        labels[str(work.relative_to(root))] = capture(
            root, work, nodes, m, key, p, c, ov
        )
    verify(root)
    seal(
        root / (key + ".json"),
        {"freeze": digest(root / "freeze.json"), "labels": labels},
    )
    print(key, "sealed", len(labels), time.strftime("%F %T"), flush=True)


def check_grid(root, key):
    paths = [
        f"{key}/{r}/{p}/{c}" for r, p, c in load(root / "protocol.json")["schedule"]
    ]
    if load(root / (key + ".json")) != {
        "freeze": digest(root / "freeze.json"),
        "labels": {k: checked(root / k) for k in paths},
    }:
        raise ValueError("bad grid")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "trial.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for action in sys.argv[2:]:
        if action == "prepare":
            prepare(root, Path(Path("calibration/branch.txt").read_text().strip()))
        else:
            stage(root, action)
