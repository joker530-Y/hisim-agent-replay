"""Cold synthetic GPU probes. The only inputs to the timing update are probe data."""

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median

from calibration.step_cost import predict
from fit4060 import phase, samples, save
from runtime_clock import ratio
from stress import call

# Fresh prompt per stream. Last burst is reserved for timing evaluation.
BURSTS = [
    (1, 26624, 72),
    (2, 24576, 80),
    (3, 22528, 88),
    (4, 17408, 96),
    (4, 14912, 72),
]


def base(model, shape):
    dec = phase(shape) == "decode"
    return predict(model, shape, dec) + model["decode_cost" if dec else "prefill_cost"]


def telemetry(lines):
    fields = ["clock_mhz", "memory_mhz", "power_w", "temp_c", "busy_pct"]
    rows = []
    for line in lines:
        try:
            x = [float(s.strip()) for s in line.strip().split(",")]
        except ValueError:
            continue
        if len(x) == len(fields):
            rows.append(x)
    if len(rows) < 3:
        raise ValueError("GPU sensor samples missing")
    stats = {k: median(v) for k, v in zip(fields, zip(*rows, strict=True), strict=True)}
    clocks = [x[0] for x in rows if x[4] >= 50] or [x[0] for x in rows]
    stats["clock_mad"] = median(abs(x - median(clocks)) for x in clocks)
    stats["samples"] = len(rows)
    return stats


def calibrate(model, observed, sensors, profile, sensor_gate=True):
    bins = [[] for _ in range(7)]
    for shape, dt in observed:
        if phase(shape) == "decode":
            j = 2 + min(len(shape), 4)
        elif len(shape) == 1 and shape[0][0] == 2048:
            j = min(shape[0][1] // 8192, 2)
        else:
            continue
        bins[j].append(dt / base(model, shape))
    if sum(map(len, bins[:3])) < 25 or sum(map(len, bins[3:])) < 45:
        raise ValueError("insufficient synthetic steps")
    # Unstable clocks reduce trust in a brief probe. Fall back to the frozen
    # clock for unobserved shapes. Only training telemetry enters this gate.
    drift = sensors["clock_mad"] / max(sensors["clock_mhz"], 1)
    gate = max(0.45, 1 - 3 * drift) if sensor_gate else 1.0
    scales = []
    for j, group in enumerate(bins):
        if len(group) < 4:
            scales.append(1.0)
            continue
        center = median(group)
        radius = max(0.025, 4 * median(abs(x - center) for x in group))
        robust = mean(min(center + radius, max(center - radius, x)) for x in group)
        trust = gate * len(group) / (len(group) + (3 if j < 3 else 8))
        scales.append(max(0.78, min(1.25, 1 + trust * (robust - 1))))
    return {
        "prefill": scales[:3],
        "decode": scales[3:],
        "gate": gate,
        "counts": list(map(len, bins)),
        "noise_mean": {k: mean(v) for k, v in profile.items()},
    }


def burst(port, n, length, count, index):
    if not call(port, "flush_cache?timeout=10", b"{}").startswith(b"Cache flushed"):
        raise RuntimeError("cannot flush probe")

    def send(i):
        spec = {
            "input_ids": [145000 + index * 10 + i] * length,
            "sampling_params": {
                "ignore_eos": True,
                "temperature": 0,
                "max_new_tokens": count,
            },
        }
        data = json.loads(call(port, "generate", json.dumps(spec).encode()))[
            "meta_info"
        ]
        if data["completion_tokens"] != count or data["cached_tokens"] != 0:
            raise ValueError("incomplete synthetic burst")
        return data["id"]

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(send, range(n)))


def probe(d, port, model, profile, trace, index):
    d.mkdir()
    begin = time.monotonic()
    start = trace.stat().st_size if trace.exists() else 0
    records = []
    with (d / "sensors.csv").open("w") as stream:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "500",
            ],
            stdout=stream,
        )
        try:
            for i, params in enumerate(BURSTS[:-1]):
                records.append(burst(port, *params, i))
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
    sensors = telemetry((d / "sensors.csv").read_text().splitlines())

    def slice_events(offset, name):
        with trace.open("rb") as stream:
            stream.seek(offset)
            payload = stream.read()
        (d / name).write_bytes(payload)
        return payload.decode().splitlines()

    train = slice_events(start, "training.events")
    rows = list(samples(train, {rid for block in records for rid in block}))
    state = calibrate(model, rows, sensors, profile)
    state["id"] = index
    save(d / "state.json", state)
    save(d / "sensors.json", sensors)
    training_s = time.monotonic() - begin
    offset = trace.stat().st_size
    test = burst(port, *BURSTS[-1], len(BURSTS) - 1)
    held = list(samples(slice_events(offset, "holdout.events"), set(test)))
    if len(held) < 16:
        raise ValueError("missing independent probe")
    ungated = calibrate(model, rows, sensors, profile, False)
    scores = []
    for shape, dt in held:
        dec = phase(shape) == "decode"
        old = base(model, shape)
        adjusted = old * ratio(state, shape, dec)
        scores.append(
            {
                "phase": phase(shape),
                "actual": dt,
                "fixed": old,
                "runtime": adjusted,
                "prefill_only": old if dec else adjusted,
                "decode_only": adjusted if dec else old,
                "ungated": old * ratio(ungated, shape, dec),
            }
        )
    if {r["phase"] for r in scores} != {"decode", "prefill"}:
        raise ValueError("both step types required")
    save(d / "holdout.json", scores)
    save(
        d / "manifest.json",
        {
            "id": index,
            "train": records,
            "test": test,
            "training_s": training_s,
            "start": begin,
            "elapsed": time.monotonic() - begin,
            "wall_s": time.time(),
            "bursts": BURSTS,
        },
    )
    return state
