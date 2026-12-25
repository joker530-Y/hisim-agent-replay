"""Collect independent, cold synthetic bursts on the local GPU."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stress import call


def profile(folder, port):
    records = []
    for rep in range(2):
        for n, length in [
            (1, 1024),
            (1, 14848),
            (1, 27776),
            (2, 21120),
            (3, 14080),
            (4, 10816),
        ]:
            if not call(port, "flush_cache?timeout=10", b"{}").startswith(
                b"Cache flushed"
            ):
                raise RuntimeError("failed to flush calibration burst")

            def send(slot, length=length):
                body = {
                    "input_ids": [146000 + slot] * length,
                    "sampling_params": {
                        "ignore_eos": True,
                        "temperature": 0,
                        "max_new_tokens": 80,
                    },
                }
                meta = json.loads(call(port, "generate", json.dumps(body).encode()))[
                    "meta_info"
                ]
                if meta["completion_tokens"] != 80 or meta["cached_tokens"] != 0:
                    raise ValueError(meta)
                return meta["id"]

            with ThreadPoolExecutor(n) as pool:
                ids = list(pool.map(send, range(n)))
            records.append({"rep": rep, "n": n, "length": length, "ids": ids})
            (folder / "training.json").write_text(json.dumps(records, indent=2))
            print(rep, n, length, flush=True)


if __name__ == "__main__":
    profile(Path(sys.argv[1]), int(sys.argv[2]))
