"""Index the pinned Weka JSONL without duplicating the block arrays."""

import json
from collections import Counter

from fetch_weka import REV, ROOT, SHA, digest

# Published stats.txt for REV, including children.
EXPECTED = dict(
    roots=393,
    main_turns=56798,
    subagent=1697,
    inner_turns=42029,
    requests=98827,
    inputs=21635381376,
    outputs=106474498,
)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def normalize(trace):
    key = trace["id"]
    block = trace["block_size"]
    sessions, events = [], []

    def visit(items, sid, parent):
        prev_end = None
        overlaps = branches = turns = 0
        peak = outputs = shared = 0
        previous = None
        eligible = True
        for idx, r in enumerate(items):
            start = r["t"]
            info = {k: v for k, v in r.items() if k not in ("requests", "hash_ids")}
            info.update(session_id=sid, event_index=idx, arrival_s=start)
            events.append(info)
            if r["type"] == "subagent":
                child = f"{sid}/{idx}"
                info["child_session_id"] = child
                branches += 1
                visit(r["requests"], child, sid)
                continue
            if r["type"] not in ("s", "n") or len(r["hash_ids"]) * block != r["in"]:
                raise ValueError((key, idx, "unexpected request type or block length"))
            gap = None if prev_end is None else round(start - prev_end, 6)
            overlap = gap is not None and gap < 0
            overlaps += int(overlap)
            info.update(
                turn_id=turns,
                tool_gap_s=None if overlap else gap,
                overlap_s=-gap if overlap else 0,
            )
            prev_end = start + r["api_time"]
            turns += 1
            peak = max(peak, r["in"] + r["out"])
            outputs += r["out"]
            eligible &= r["out"] > 0 and r["in"] > 0 and r["api_time"] >= 0
            ids = r["hash_ids"]
            if previous and ids and previous[0] == ids[0]:
                shared += 1
            previous = ids
        sessions.append(
            dict(
                session_id=sid,
                parent=parent,
                turns=turns,
                children=branches,
                overlaps=overlaps,
                peak=peak,
                outputs=outputs,
                same_first_block=shared,
                serial=bool(eligible and turns and not branches and not overlaps),
            )
        )

    visit(trace["requests"], key, None)
    return sessions, events


def index():
    path = ROOT / "traces.jsonl"
    if digest(path) != SHA:
        raise ValueError("Weka SHA-256 mismatch")
    counts, roots = Counter(), {}
    with (
        path.open("rb") as src,
        (ROOT / "events.tmp").open("w", encoding="utf8") as out,
    ):
        offset = 0
        for line in src:
            trace = json.loads(line)
            key = trace["id"]
            if key in roots:
                raise ValueError("duplicate trace " + key)
            sessions, events = normalize(trace)
            roots[key] = dict(
                offset=offset,
                length=len(line),
                block_size=trace["block_size"],
                scope=trace["hash_id_scope"],
                sessions=sessions,
            )
            offset += len(line)
            counts["main_turns"] += sessions[-1]["turns"]
            counts["inner_turns"] += sum(s["turns"] for s in sessions[:-1])
            counts["sessions"] += len(sessions)
            counts["serial_roots"] += int(sessions[-1]["serial"])
            for e in events:
                counts[e["type"]] += 1
                if e["type"] != "subagent":
                    counts["inputs"] += e["in"]
                    counts["outputs"] += e["out"]
                    counts["overlaps"] += int(e["overlap_s"] > 0)
                out.write(dump(e) + "\n")
    counts["roots"] = len(roots)
    counts["requests"] = counts["s"] + counts["n"]
    print(counts)
    for name, expected in EXPECTED.items():
        if counts[name] != expected:
            raise ValueError(f"{name}: {counts[name]} vs {expected} in stats.txt")
    (ROOT / "events.tmp").replace(ROOT / "events.jsonl")
    meta = dict(revision=REV, sha256=SHA, counts=counts, roots=roots)
    (ROOT / "index.tmp").write_text(dump(meta), encoding="utf8")
    (ROOT / "index.tmp").replace(ROOT / "index.json")
    (ROOT / "stats.json").write_text(
        json.dumps(
            dict(revision=REV, sha256=SHA, counts=counts, verified_against=EXPECTED),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


def select(prefix="", capacity=None):
    prefix, *branch = prefix.split("/")
    meta = json.loads((ROOT / "index.json").read_text(encoding="utf8"))
    if meta["sha256"] != SHA:
        raise ValueError("wrong index revision")
    choices = []
    for key, info in meta["roots"].items():
        s = info["sessions"][-1]
        if prefix:
            if key.startswith(prefix):
                choices.append(key)
        elif (
            s["serial"]
            and s["turns"] >= 3
            and s["same_first_block"] >= 2
            and (capacity is None or s["peak"] <= capacity)
        ):
            choices.append(key)
    if not choices or (prefix and len(choices) != 1):
        raise ValueError("no unique matching conversation")

    def rank(k):
        s = meta["roots"][k]["sessions"][-1]
        return (s["peak"] > 40960, s["outputs"], s["peak"], k)

    key = min(choices, key=rank)
    info = meta["roots"][key]
    with (ROOT / "traces.jsonl").open("rb") as src:
        src.seek(info["offset"])
        trace = json.loads(src.read(info["length"]))
    if trace["id"] != key:
        raise ValueError("invalid offset")
    for component in branch:
        if not component.isdecimal():
            raise ValueError("expected a child event index")
        event = trace["requests"][int(component)]
        if event["type"] != "subagent":
            raise ValueError("not a child session")
        trace = dict(trace, id=f"{trace['id']}/{int(component)}", requests=event["requests"])
    return trace


if __name__ == "__main__":
    index()
    print(normalize(select())[0])
