"""Paired ordered and natural controls on separate, cold-started SGLang servers."""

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

from blind_trial import digest
from branch_capture import checked, fingerprint, overlay
from complex_replay import compile_weka
from complex_replay import replay as natural
from complex_trial import audit, seal
from fit4060 import load, save
from matrix_trial import POLICIES, settings
from ordered_replay import replay as fixed
from ordered_replay import waves
from stress import call, count, counters
from weka_data import dump, select


def setup(root):
    if (root / "capture.json").exists():
        raise ValueError("already prepared")
    src = Path("presets/4060/fork")
    for f in ["commit.txt", "feedback.json", "full-table.json"]:
        shutil.copyfile(src / f, root / f)
    config = load(src / "config.json")
    config["predictor"]["database_path"] = str(root / "full-table.json")
    save(root / "config.json", config)
    m = load(src / "protocol.json")
    m.update(
        tags={"fork": ["b699b717", "04dba6fe"], "join": ["fe1121fb", "eb48065a"]},
        cases=[[tag, p, 49152] for tag in ("fork", "join") for p in POLICIES]
        + [["fork", "priority", 81920]],
        cpu={"fixed": 3, "natural": 5},
        gpu={"fixed": 10, "natural": 10},
        waves={},
        metric="fixed mean absolute difference in total hit rates <=0.05 pp and central 90% PI coverage >=90%; separate natural control",
    )
    for tag, ids in m["tags"].items():
        nodes = compile_weka(list(map(select, ids)), **m["params"])
        (root / (tag + ".json")).write_text(dump(nodes))
        m["waves"][tag] = waves(nodes, m["limit"])
    save(root / "protocol.json", m)
    files = [
        Path(n)
        for n in [
            "ordered_trial.py",
            "ordered_gate.py",
            "ordered_replay.py",
            "complex_replay.py",
            "matrix_trial.py",
            "matrix_probe.py",
            "branch_capture.py",
            "calibration/kv_probe.py",
            "calibration/step_cost.py",
            "complex_trial.py",
            "serve-matrix.sh",
            "stress.py",
            "matrix_score.py",
            "fit4060.py",
            "weka_data.py",
            "fetch_weka.py",
            "blind_report.py",
            "blind_trial.py",
        ]
    ]
    files.extend(
        root / f
        for f in [
            "protocol.json",
            "commit.txt",
            "feedback.json",
            "config.json",
            "full-table.json",
            "fork.json",
            "join.json",
        ]
    )
    seal(root / "capture.json", {str(path): digest(path) for path in files})


def verify_files(files):
    for f, v in files.items():
        if digest(f) != v:
            raise ValueError(("file changed", f))


def jobs(m, device):
    for i in range(1, max(m[device].values()) + 1):
        items = [
            (mode, i, t, p, c)
            for mode, n in m[device].items()
            if i <= n
            for t, p, c in m["cases"]
        ]
        Random(314159 + i).shuffle(items)
        yield from items


def workdir(root, key, mode, rep, t, p, c):
    return root / key / mode / str(rep) / t / p / str(c)


def gate_overlay(root):
    dest = overlay(root)
    shutil.copyfile("ordered_gate.py", dest / "ordered_gate.py")
    path = dest / "sglang/srt/managers/scheduler.py"
    if path.is_symlink():
        raise ValueError("cannot edit upstream")
    with path.open("a") as stream:
        stream.write(
            "\nfrom ordered_gate import install as _ordered_install\n_ordered_install(Scheduler)\n"
        )
    return dest


def capture(root, work, nodes, m, key, p, c, ov, mode):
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
            replay = fixed if mode == "fixed" else natural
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
    if mode == "fixed" and result["sent"] != stats["arrival"]:
        raise ValueError("admission order")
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


def validate_grid(root, key):
    m = load(root / "protocol.json")
    name = "cpu" if key == "sim" else "gpu"
    labels = {}
    for job in jobs(m, name):
        d = workdir(root, key, *job)
        labels[str(d.relative_to(root))] = checked(d)
    if load(root / (key + ".seal")) != labels:
        raise ValueError("grid mismatch")


def run(root, key):
    if key not in ["sim", "gpu"]:
        raise ValueError(key)
    verify_files(load(root / "capture.json"))
    if key == "gpu":
        verify_files(load(root / "forecast.seal"))
        validate_grid(root, "sim")
    m = load(root / "protocol.json")
    nodes = {t: load(root / (t + ".json")) for t in m["tags"]}
    ovs = {"fixed": gate_overlay(root), "natural": overlay(root)}
    labels = {}
    for mode, i, t, p, c in jobs(m, "cpu" if key == "sim" else "gpu"):
        work = workdir(root, key, mode, i, t, p, c)
        labels[str(work.relative_to(root))] = capture(
            root, work, nodes[t], m, key, p, c, ovs[mode], mode
        )
    verify_files(load(root / "capture.json"))
    seal(root / (key + ".seal"), labels)
    print("sealed", key, len(labels), time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "ordered.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for cmd in sys.argv[2:]:
        if cmd == "setup":
            setup(root)
        else:
            run(root, cmd)
