"""Trace pinned Python TreeCore and scheduler. Phase reset is opt-in only."""

import atexit
import json
import os
import shutil
import time
from functools import wraps
from pathlib import Path

_stream = None


def emit(kind, **fields):
    global _stream
    if _stream is None:
        _stream = open(os.environ["CACHE_EVENTS"], "a", encoding="utf8", buffering=1)  # noqa: SIM115
        atexit.register(_stream.close)
    _stream.write(
        json.dumps(
            dict(t=time.monotonic(), event=kind, **fields),
            separators=(",", ":"),
            default=str,
        )
        + "\n"
    )


def node_fields(node, base):
    n = node
    depth = 0
    tag = None
    while n.parent is not None:
        depth += len(n.key)
        if n.key.token_ids:
            tag = n.key.token_ids[0]
        n = n.parent
    return {
        "node": node.id,
        "depth": depth,
        "tag": tag,
        "locks": node.component_data[base].lock_ref,
        "size": len(node.key) if node.key is not None else 0,
    }


def tree(cls, base):
    match = cls.match_prefix

    @wraps(match)
    def matched(self, params):
        result = match(self, params)
        emit(
            "match",
            rid=getattr(params.req, "rid", None),
            tag=params.key.token_ids[0] if len(params.key) else None,
            requested=len(params.key),
            hit=result.device_prefix_len,
            node=result.last_device_node,
        )
        return result

    cls.match_prefix = matched
    delete = cls._delete_unbacked_device_leaf

    @wraps(delete)
    def removed(self, node, *a, **kw):
        fields = node_fields(node, base)
        result = delete(self, node, *a, **kw)
        emit("evict", **fields)
        return result

    cls._delete_unbacked_device_leaf = removed

    def change(method, kind):
        @wraps(method)
        def changed(self, node_id, *a, **kw):
            node = self.node_by_id(node_id)
            result = method(self, node_id, *a, **kw)
            emit(kind, **node_fields(node, base))
            return result

        return changed

    cls.inc_lock_ref = change(cls.inc_lock_ref, "lock")
    cls.dec_lock_ref = change(cls.dec_lock_ref, "unlock")


def scheduler(cls):
    flush = cls.flush_cache

    @wraps(flush)
    def flushed(self, *a, **kw):
        ok = flush(self, *a, **kw)
        if ok:
            planner = self.schedule_planner
            before = planner._waiting_prefix_refresh_calls
            if os.environ.get("RESET_REFRESH_PHASE") == "1":
                planner._waiting_prefix_refresh_calls = 0
            emit("flush", before=before, after=planner._waiting_prefix_refresh_calls)
        return ok

    cls.flush_cache = flushed
    receive = cls.process_input_requests

    @wraps(receive)
    def incoming(self, recv_reqs, *a, **kw):
        for r in recv_reqs:
            if hasattr(r, "input_ids") and hasattr(r, "rid"):
                emit(
                    "arrival",
                    rid=r.rid,
                    refresh=self.schedule_planner._waiting_prefix_refresh_calls,
                )
        return receive(self, recv_reqs, *a, **kw)

    cls.process_input_requests = incoming
    run = cls.run_batch

    @wraps(run)
    def measured(self, batch, *a, **kw):
        start = time.monotonic()
        if batch.reqs and batch.seq_lens_cpu is not None:
            lengths = batch.seq_lens_cpu.tolist()
            extends = (
                [1] * len(lengths)
                if batch.forward_mode.is_decode()
                else batch.extend_lens
            )
            if extends is not None:
                shape = [[int(x), int(y - x)] for x, y in zip(extends, lengths)]
                emit(
                    "step",
                    start=start,
                    rids=[r.rid for r in batch.reqs],
                    shape=shape,
                    refresh=self.schedule_planner._waiting_prefix_refresh_calls,
                )
        return run(self, batch, *a, **kw)

    cls.run_batch = measured


def overlay(source, dest):
    # Real directories with symlinked unmodified files. Copy only patched modules.
    source = Path(source).resolve()
    dest = Path(dest)
    edits = {
        "srt/managers/scheduler.py": "scheduler(Scheduler)",
        "srt/mem_cache/unified_cache/unified_tree_core.py": "tree(UnifiedTreeCore, BASE_COMPONENT_TYPE)",
    }
    for p in source.rglob("*"):
        rel = p.relative_to(source)
        if "__pycache__" in rel.parts or not p.is_file():
            continue
        q = dest / "sglang" / rel
        q.parent.mkdir(exist_ok=True, parents=True)
        if str(rel) in edits:
            q.write_text(
                p.read_text()
                + "\nimport kv_probe as _probe\n_probe."
                + edits[str(rel)]
                + "\n"
            )
        else:
            q.symlink_to(p)
    shutil.copyfile(__file__, dest / "kv_probe.py")
    if os.environ.get("STEP_MODEL"):
        sim = source.parents[1] / "tools/sglang-simulator/src/sglang_simulator"
        for path in sim.rglob("*"):
            rel = path.relative_to(sim)
            if "__pycache__" in rel.parts or not path.is_file():
                continue
            target = dest / "sglang_simulator" / rel
            target.parent.mkdir(exist_ok=True, parents=True)
            if str(rel) == "time_predictor/replay.py":
                target.write_text(
                    path.read_text()
                    + """
if os.getenv('STEP_MODEL'):
    from step_cost import install
    install(ReplayTimePredictor, os.environ['STEP_MODEL'])
"""
                )
            else:
                target.symlink_to(path)
        shutil.copyfile(Path(__file__).with_name("step_cost.py"), dest / "step_cost.py")


if __name__ == "__main__":
    import sys

    overlay(*sys.argv[1:])
