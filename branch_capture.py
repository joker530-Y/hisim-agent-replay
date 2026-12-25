"""Fresh, isolated per-trace servers. The CPU path has no GPU outcome input."""

import fcntl
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from blind_report import trace_windows
from blind_trial import digest
from fit4060 import load, save
from matrix_score import align, verify, verify_choices
from matrix_trial import POLICIES, prepared, settings
from stress import call, run


def fingerprint(folder):
    return {
        str(p.relative_to(folder)): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "sealed.json"
    }


def checked(folder):
    if load(folder / "sealed.json") != fingerprint(folder):
        raise ValueError(("changed capture", folder))
    return digest(folder / "sealed.json")


def overlay(root):
    home = Path(os.getenv("HISIM_HOME", Path.home() / "modelscope_2027"))
    sg = home / "sglang"
    if (
        subprocess.check_output(["git", "-C", sg, "rev-parse", "HEAD"]).decode().strip()
        != (root / "commit.txt").read_text().strip()
    ):
        raise ValueError("upstream revision changed")
    subprocess.run(
        [
            "git",
            "-C",
            sg,
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "python",
            "tools/sglang-simulator",
        ],
        check=True,
    )
    dest = Path(tempfile.mkdtemp(prefix="branch-", dir=home))
    subprocess.run(
        [sys.executable, "matrix_probe.py", sg / "python/sglang", dest],
        check=True,
        env=dict(os.environ, STEP_MODEL=str(root / "feedback.json")),
    )
    return dest


def audit(folder, m, key, p):
    (events,) = trace_windows(folder, key, ["A1"])
    decisions = verify_choices(events, p)
    batches = align(folder, key, "A1", events, m)
    return events, batches, decisions


def capture(root, stage, tag, p, c, work, overlay_dir, model=None):
    key = "sim" if model else "gpu"
    if (work / "sealed.json").exists():
        checked(work)
        return
    if work.exists():
        work.rename(Path(tempfile.mkdtemp(dir=root, prefix="incomplete-")) / "fragment")
    (work / "A1").mkdir(parents=True)
    m = load(root / stage / tag / "manifest.json")
    data = prepared(m)
    if [[s for s, _ in plan] for plan in data] != m["requests"]:
        raise ValueError("trace drift")
    cfg = settings(m, p, c)
    env = dict(
        os.environ,
        RESET_REFRESH_PHASE="1",
        HISIM_CONFIG=str(root / "config.json"),
        CACHE_EVENTS=str(work / f"{key}.events"),
        TRACE_OVERLAY=str(overlay_dir),
    )
    if model:
        env.update(STEP_MODEL=str(model), CUDA_VISIBLE_DEVICES="")
    else:
        env.pop("STEP_MODEL", None)
    log = work / "server.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    start = time.monotonic()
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
            cfg.update(
                device="cpu" if model else "cuda", random_seed=32, dtype="bfloat16"
            )
            if any(info[k] != v for k, v in cfg.items()):
                raise ValueError(
                    [(k, info[k], v) for k, v in cfg.items() if info[k] != v]
                )
            save(
                work / "settings.json",
                {
                    **cfg,
                    "model": info["model_path"],
                    "clock": digest(model) if model else None,
                },
            )
            for j, group in enumerate(m["orders"]["A"]):
                val = run(
                    port,
                    [data[i] for i in group],
                    work / "A1" / f"{j}-{key}.json",
                    cold=j == 0,
                )
                print(
                    time.strftime("%H:%M:%S"),
                    work.relative_to(root),
                    j + 1,
                    round(val["elapsed"], 2),
                    flush=True,
                )
        finally:
            server.terminate()
            server.wait(timeout=180)
    if model and "RTX4060 step model active True" not in log.read_text():
        raise ValueError("CPU time predictor missing")
    _, _, decisions = audit(work, m, key, p)
    save(
        work / "status.json",
        {"decisions": decisions, "elapsed": time.monotonic() - start},
    )
    save(work / "sealed.json", fingerprint(work))


def hardware(root, stage):
    lock = (root / "gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify(root / "base.sha256")
    grid = root / stage
    if stage == "blind":
        verify(root / "freeze.sha256")
    ov = overlay(root)
    labels = {}
    for rep, t, p, c in load(grid / "protocol.json")["schedule"]:
        where = grid / "gpu" / str(rep) / t / p / str(c)
        capture(root, stage, t, p, c, where, ov)
        labels[str(where.relative_to(grid))] = checked(where)
    verify(root / "base.sha256")
    if stage == "blind":
        verify(root / "freeze.sha256")
    save(grid / "hardware.json", labels)
    print("sealed", len(labels), time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    hardware(Path(sys.argv[1]).resolve(), sys.argv[2])
