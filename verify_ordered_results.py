"""Check the published CSVs without the runtime, source traces or GPU."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean, pvariance


def read(name):
    with (Path(__file__).parent / "results" / f"ordered-{name}.csv").open(
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def key(r):
    return r["mode"], r["tag"], r["policy"], int(r.get("cap", r.get("capacity")))


def check(ok):
    if not ok:
        raise ValueError("Inconsistent experiment summary")


def verify():
    cells = read("cells")
    pairs = read("pairs")
    intervals = read("intervals")
    lookup = {key(v): v for v in intervals}
    check(len(cells) == len(lookup) == len(intervals) == 18 and len(pairs) == 180)
    check({key(r) for r in cells} == set(lookup) == {key(r) for r in pairs})
    for cell in cells:
        r = lookup[key(cell)]
        rows = [x for x in pairs if key(x) == key(cell)]
        check(sorted(int(x["rep"]) for x in rows) == list(range(1, 11)))
        n, p, lo, hi = map(int, (r["tokens"], r["point"], r["lo"], r["hi"]))
        check(0 <= lo <= p <= hi <= n)
        gpu = []
        for x in rows:
            y = round(float(x["gpu_pct"]) * n / 100)
            gpu.append(y * 100 / n)
            check(isclose(float(x["sim_pct"]), p * 100 / n, abs_tol=1e-10))
            check(isclose(float(x["error"]), abs(p - y) * 100 / n, abs_tol=1e-10))
            check(int(x["covered"]) == int(lo <= y <= hi))
            check(isclose(float(x["width"]), (hi - lo) * 100 / n, abs_tol=1e-10))
        check(isclose(pvariance(gpu), float(cell["variance"]), abs_tol=1e-10))
        check(
            isclose(
                pvariance(gpu) + (mean(gpu) - p * 100 / n) ** 2,
                float(cell["mse"]),
                abs_tol=1e-10,
            )
        )
        check(sum(int(x["covered"]) for x in rows) == int(cell["coverage"]))
        check(
            isclose(
                mean(float(x["error"]) for x in rows), float(cell["mae"]), abs_tol=1e-10
            )
        )
    for mode in ("fixed", "natural"):
        part = [x for x in pairs if x["mode"] == mode]
        check(len(part) == 90)
        print(
            mode,
            "MAE (pp)",
            round(mean(float(x["error"]) for x in part), 6),
            "covered",
            sum(int(x["covered"]) for x in part),
            "/",
            len(part),
        )


if __name__ == "__main__":
    verify()
