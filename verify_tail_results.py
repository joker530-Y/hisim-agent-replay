"""Verify public aggregate metrics without GPU, model weights or private capture files."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median


def require(flag):
    if not flag:
        raise ValueError("inconsistent tail benchmark")


def read(name):
    with (Path(__file__).parent / "results" / f"tail-{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def verify():
    data = defaultdict(dict)
    targets = {}
    cases = defaultdict(list)
    for r in read("pairs"):
        k = r["tag"], r["policy"], int(r["cap"]), int(r["rep"])
        t = r["method"]
        y, n, p, lo, hi = [int(r[x]) for x in ("actual", "n", "point", "lo", "hi")]
        require(0 <= lo <= p <= hi <= n and 0 <= y <= n and k not in data[t])
        require(targets.setdefault(k, (y, n)) == (y, n))
        miss = max(0, lo - y, y - hi)
        values = (
            100 * abs(y - p) / n,
            int(not miss),
            100 * (hi - lo) / n,
            100 * (hi - lo + 40 * miss) / n,
        )
        for name, val in zip(
            ("error", "covered", "width", "score"), values, strict=True
        ):
            require(isclose(float(r[name]), val, abs_tol=1e-9))
        data[t][k] = values
        if t == "bounded":
            cases[k[:3]].append((p, lo, hi, y, n))
    grid = {
        (t, p, c, i)
        for t in ("parallel", "long")
        for p in ("lru", "slru", "tlru", "priority")
        for c in (49152, 81920)
        for i in range(1, 11)
    }
    require(set(data) == {"bounded", "previous", "adaptive", "constant", "raw", "full"})
    for method, rows in data.items():
        require(set(rows) == grid)
        print(
            method,
            "MAE, coverage, width, interval score:",
            *[round(mean(x), 6) for x in zip(*rows.values(), strict=True)],
        )
    floor = []
    ceiling = 0
    for group in cases.values():
        require(len({(p, l, h, n) for p, l, h, y, n in group}) == 1)
        n = group[0][4]
        a = sorted(v[3] for v in group)
        floor.append(100 * mean(abs(y - median(a)) for y in a) / n)
        d = group[0][2] - group[0][1]
        ceiling += max(sum(lo <= y <= lo + d for y in a) for lo in a)
    print(
        "sample MAE floor",
        round(mean(floor), 6),
        "max coverage for same per-cell widths",
        ceiling,
        "/160",
    )
    bins = read("events")
    total = bins[0]
    for k in ("n", "observed"):
        require(int(total[k]) == sum(int(x[k]) for x in bins[1:]))
    for k in ("rate", "predicted", "raw", "brier", "brier_raw"):
        require(
            isclose(
                float(total[k]),
                sum(int(x["n"]) * float(x[k]) for x in bins[1:]) / int(total["n"]),
                abs_tol=1e-10,
            )
        )


if __name__ == "__main__":
    verify()
