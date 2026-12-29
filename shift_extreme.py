"""Deterministic fork/join stress traces with cache contention and parent resumption."""

from random import Random

from complex_replay import validate


def generate(kind, seed=202712, waves=3, branches=6, turns=4):
    if kind not in ("burst", "resume") or min(waves, branches, turns) < 1:
        raise ValueError("invalid stress shape")
    rng = Random(seed)

    def tokens(n):
        return [rng.randrange(300, 30000) for _ in range(n)]

    nodes = []

    def add(s, i, ids, deps, wait, priority):
        if len(ids) > 32600:
            raise ValueError("context limit")
        key = f"{s}:{i}"
        nodes.append(
            {
                "id": key,
                "session": s,
                "turn": i,
                "wait": [(v, "end") for v in deps],
                "gap": wait,
                "input_ids": ids[:],
                "output": rng.randint(6, 22),
                "priority": priority,
            }
        )
        return key

    parent = tokens(10880)
    pending = []
    streams = {}
    for wave in range(waves):
        parent.extend(tokens(480))
        root = add("parent", wave, parent, pending, 0, 3)
        pending = []
        for b in range(branches):
            shared = kind == "burst"
            sid = f"branch{b}" if shared else f"wave{wave}-{b}"
            if sid not in streams:
                prefix = parent[:6144] if shared else tokens(4096)
                streams[sid] = prefix + tokens(rng.randint(5400, 8600))
            prev = root
            for i in range(turns):
                streams[sid].extend(tokens(rng.randint(170, 610)))
                index = wave * turns + i if shared else i
                gap = 0 if shared else 0.002 * ((b + i + wave) % 5)
                prev = add(sid, index, streams[sid], [prev], gap, (b + wave) % 4)
            pending.append(prev)
    add("parent", waves, parent + tokens(640), pending, 0, 3)
    validate(nodes)
    return nodes
