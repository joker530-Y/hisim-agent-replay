"""Replay HiSim only. Pairing with frozen GPU responses is done offline."""

import json
import sys
from pathlib import Path

from stress import IDS, call, prepare, run


def variant(folder, mode, port):
    settings = json.loads((folder / "base/config.json").read_text())
    server = json.loads(call(port, "server_info"))
    if server["device"] != "cpu" or settings["ids"] != IDS:
        raise ValueError(mode)
    for k in [
        "page_size",
        "radix_eviction_policy",
        "max_running_requests",
        "context_length",
        "enable_metrics",
        "disable_overlap_schedule",
        "chunked_prefill_size",
        "capacity",
        "model",
    ]:
        if (
            server[
                {"capacity": "max_total_num_tokens", "model": "model_path"}.get(k, k)
            ]
            != settings[k]
        ):
            raise ValueError(k)
    out = folder / mode
    out.mkdir()
    plans = [prepare(key, i) for i, key in enumerate(IDS)]
    for rep in range(1, settings["repeats"] + 1):
        for n in settings["levels"]:
            result = run(port, plans[:n], out / f"{rep}-{n}-sim.json")
            print(mode, rep, n, result["elapsed"], result["evicted"], flush=True)


if __name__ == "__main__":
    variant(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
