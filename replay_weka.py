"""Closed-loop replay of a serial Weka root in a single persistent HiSim runner."""

import argparse
import hashlib
import json
import os
from array import array
from pathlib import Path

from fetch_weka import REV
from weka_data import dump, normalize, select


def make_tokens(trace):
    # Local block ids cannot be compared across roots. Keep each distinct
    # block's first token unique, so no spurious partial prefix is introduced.
    table = {}
    size = trace["block_size"]
    for request in trace["requests"]:
        tokens = []
        for h in request["hash_ids"]:
            if h not in table:
                if len(table) >= 150000:
                    raise ValueError(
                        "too many distinct blocks for the model vocabulary"
                    )
                key = f"{trace['id']}:{h}".encode()
                table[h] = [100 + len(table), *hashlib.shake_256(key).digest(size - 1)]
            tokens.extend(table[h])
        yield tokens


def replay(trace, send, out, *, backend="HiSim CPU replay"):
    sessions, events = normalize(trace)
    if not sessions[-1]["serial"]:
        raise ValueError("requires a serial root without overlaps or subagents")
    end = 0.0
    rows = []
    for e, ids in zip(events, make_tokens(trace), strict=True):
        # Blocking send must complete before advancing virtual time to the next turn.
        gap = 0.0 if not rows else e["tool_gap_s"]
        start = end + gap
        token_sha = hashlib.sha256(array("I", ids).tobytes()).hexdigest()
        result = send(ids, e["out"], gap)
        if (result["input_length"], result["output_length"]) != (e["in"], e["out"]):
            raise ValueError(f"length mismatch at turn {e['turn_id']}")
        hits = result["final_device_hit_len"]
        duration = result["last_event_time"] - result["created_time"]
        if not 0 <= hits <= len(ids) or not 0 < duration < float("inf"):
            raise ValueError("invalid backend result")
        end = start + duration
        row = dict(
            **e,
            input_digest=token_sha,
            sim_start_s=start,
            sim_end_s=end,
            sim_service_s=duration,
            cached_tokens=hits,
            rid=result["rid"],
        )
        out.write(dump(row) + "\n")
        out.flush()
        rows.append(row)
        print(
            f"turn={len(rows)} input={len(ids)} output={e['out']} hit={hits} end={end:.3f}",
            flush=True,
        )
    hits = sum(r["cached_tokens"] for r in rows)
    total = sum(r["in"] for r in rows)
    return dict(
        revision=REV,
        session_id=trace["id"],
        backend=backend,
        input_source="synthetic token ids from local Weka blocks",
        turns=len(rows),
        input_tokens=total,
        output_tokens=sum(r["out"] for r in rows),
        cached_tokens=hits,
        hit_ratio=hits / total,
        sim_end_s=end,
        source_end_s=events[-1]["arrival_s"] + events[-1]["api_time"] - events[0]["arrival_s"],
        origin_s=events[0]["arrival_s"],
        gap_s=sum(r["tool_gap_s"] or 0 for r in rows),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", default="")
    p.add_argument("--capacity", type=int, default=131072)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    trace = select(args.id, args.capacity)
    info = normalize(trace)[0][-1]
    if not info["serial"] or info["peak"] > args.capacity:
        raise ValueError(f"unsupported session or insufficient capacity: {info}")
    root = Path(os.environ["SGLANG_SRC"])
    sim = root / "tools/sglang-simulator"
    out = Path(os.environ["WEKA_RUN"])
    os.environ.update(
        SGLANG_SIMULATOR_CONFIG_PATH=str(sim / "examples/sim_configs/replay.json"),
        SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
        SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1",
    )
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral
    from sglang_simulator.dataset import GenericRequest, SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig

    config = ServerArgs(
        model_path=str(args.model or sim / "test/assets/qwen3-8b"),
        tokenizer_path=str(args.model or sim / "examples/assets/tokenizer"),
        port=get_free_port_below_ephemeral(),
        device="cpu",
        load_format="dummy",
        page_size=1,
        max_total_tokens=args.capacity,
        context_length=args.capacity,
        max_running_requests=1,
        disable_overlap_schedule=True,
    )
    runner = SGLangBenchmarkRunner(config, output_dir=os.environ["WEKA_TMP"])
    seen = set()

    def send(ids, length, gap):
        req = GenericRequest(
            token_ids=ids,
            input_length=len(ids),
            output_length=length,
            custom_params={"created_time": gap},
        )
        m = runner.benchmark(BenchmarkConfig(), SimpleDataset(reqs=[req]))
        if not m or m["completed"] != 1:
            raise RuntimeError("incomplete simulation")
        stat = runner.get_request_stats()[-1]
        if (
            stat["rid"] in seen
            or m["total_input"] - m["total_new_input"] != stat["final_device_hit_len"]
        ):
            raise RuntimeError("stale or inconsistent HiSim counters")
        seen.add(stat["rid"])
        return stat

    try:
        with (out / "turns.jsonl").open("w") as f:
            summary = replay(trace, send, f)
        summary.update(
            capacity=args.capacity,
            model=config.model_path,
            page_size=1,
            source_commit=os.environ["SGLANG_SHA"],
            clock="virtual",
            block_size=trace["block_size"],
            scope=trace["hash_id_scope"],
            generated_text=False,
            cache_policy="lru",
        )
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(summary)
    finally:
        runner.shutdown()


if __name__ == "__main__":
    main()
