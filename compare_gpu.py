"""Compare one isolated local SGLang server with a completed HiSim run."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener
from replay_weka import replay
from verify_weka import check
from weka_data import dump, select


def compare(cpu, target, port):
    base = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))

    def call(route, body=None):
        request = Request(
            base + route,
            data=None if body is None else dump(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(request, timeout=300) as response:
            return response.read()

    ref = json.loads((cpu / "summary.json").read_bytes())
    if ref["backend"] != "HiSim CPU replay":
        raise ValueError("expected HiSim results")
    baseline = check(cpu)
    info = json.loads(call("/server_info"))
    expected = dict(
        model_path=ref["model"],
        max_total_tokens=ref["capacity"],
        max_total_num_tokens=ref["capacity"],
        context_length=ref["capacity"],
        disable_overlap_schedule=True,
        chunked_prefill_size=2048,
        page_size=ref["page_size"],
        radix_eviction_policy=ref["cache_policy"],
        max_running_requests=1,
        device="cuda",
    )
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError((key, info.get(key), value))
    trace = select(ref["session_id"])
    target.mkdir(parents=True, exist_ok=False)
    if not call("/flush_cache?timeout=10", {}).startswith(b"Cache flushed"):
        raise RuntimeError("failed to clear cache")
    raw = (target / "responses.jsonl").open("w")

    def send(ids, length, gap):
        time.sleep(gap)
        start = time.monotonic()
        response = json.loads(
            call(
                "/generate",
                dict(
                    input_ids=ids,
                    sampling_params=dict(
                        max_new_tokens=length, temperature=0, ignore_eos=True
                    ),
                    stream=False,
                ),
            )
        )
        elapsed = time.monotonic() - start
        raw.write(dump(response) + "\n")
        raw.flush()
        meta = response["meta_info"]
        if meta["finish_reason"]["type"] != "length":
            raise RuntimeError(meta["finish_reason"])
        return dict(
            input_length=meta["prompt_tokens"],
            output_length=meta["completion_tokens"],
            final_device_hit_len=meta["cached_tokens"],
            created_time=0,
            last_event_time=elapsed,
            rid=meta["id"],
        )

    with raw, (target / "turns.jsonl").open("w") as out:
        summary = replay(trace, send, out, backend="SGLang CUDA /generate")
    summary.update(
        capacity=ref["capacity"],
        model=ref["model"],
        page_size=ref["page_size"],
        cache_policy=ref["cache_policy"],
        clock="elapsed HTTP plus recorded gaps",
        generated_text=True,
        source_commit=os.environ["SGLANG_SHA"],
        server=expected,
    )
    if summary["source_commit"] != ref["source_commit"]:
        raise ValueError("source commit mismatch")
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    measured = check(target)
    rows = []
    for i, ((a, x), (b, y)) in enumerate(zip(baseline, measured, strict=True)):
        if a != b:
            raise ValueError(f"token digest mismatch turn {i + 1}")
        rows.append(dict(turn=i + 1, sim=x, gpu=y, difference=x - y))
    report = dict(
        session=ref["session_id"],
        cpu_run=cpu.name,
        turns=rows,
        sim_ratio=ref["hit_ratio"],
        gpu_ratio=summary["hit_ratio"],
        absolute_error_pp=abs(ref["hit_ratio"] - summary["hit_ratio"]) * 100,
    )
    (target / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cpu", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--port", type=int, default=31632)
    args = p.parse_args()
    compare(args.cpu, args.target, args.port)
