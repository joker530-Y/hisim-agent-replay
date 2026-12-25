"""Separate predictions, scores and controls for the short-workload follow-up."""

import sys
import time
from pathlib import Path

from blind_report import csv_write
from blind_trial import digest
from fit4060 import load, save
from prefix_extract import metadata
from prefix_model import predict
from prefix_sensitivity import midpoint
from runtime_export import one
from runtime_report import cohort, summarize, target
from weighted_study import measures


def seal(root):
    files = [root / "protocol.json", root / "short.json"]
    cfg = load(root / "short.json")
    names = load(root / "protocol.json")["schedule"]
    src = Path(load(root / names[0] / "plan.json")["source"])
    waves = metadata(src)
    orders = load(src / "manifest.json")["orders"]
    save(root / "spec.json", waves)
    files.append(root / "spec.json")
    for name in names:
        d = root / name
        if not (d / "success").exists():
            raise ValueError("missing " + name)
        for i, s in enumerate(load(d / "plan.json")["workers"]):
            if (
                f"Bracket role {s} {i - 1}"
                not in (d / str(s) / "server.log").read_text()
            ):
                raise ValueError("wrong clock role")
        one(d, waves, orders, cfg["table"])
        frozen = load(d / "predicted.json")
        draws = load(d / "simulated.json")["draws"]
        points, risks = predict(draws, waves, orders, cfg["table"])
        start = time.perf_counter()
        alt, changed = midpoint(
            draws, {"arms": {"full": points}, "risks": risks}, waves
        )
        frozen["timing"]["elapsed_s"] += time.perf_counter() - start
        frozen["outputs"]["midpoint"] = alt
        frozen["changed"] = changed
        save(d / "followup.json", frozen)
        files.extend([d / "followup.json", d / "simulated.json", d / "plan.json"])
    save(root / "sealed.json", {str(f.relative_to(root)): digest(f) for f in files})


def score(root):
    if any(digest(root / k) != v for k, v in load(root / "sealed.json").items()):
        raise ValueError("invalid seal")
    series = load(root / "protocol.json")["schedule"]
    waves = load(root / "spec.json")
    cfg = load(root / "short.json")
    labels = {}
    for i, name in enumerate(series, 1):
        labels[i], _, _ = target(root, name, waves)
    save(root / "labels.json", labels)
    records = []
    details = []
    arms = ("static", "dynamic", "midpoint")
    for i, name in enumerate(series, 1):
        forecast = load(root / name / "followup.json")
        for period in ("matched", "block", "all"):
            ref = {
                k: y
                for j, g in labels.items()
                for k, y in g.items()
                if (
                    period == "all"
                    or (period == "block" and cohort(i) == cohort(j))
                    or i == j
                )
            }
            for arm in arms:
                points = forecast["outputs"][arm]
                metrics, rows = measures(points, ref, {"volatile": cfg["volatile"]})
                seconds = forecast["timing"][
                    "static_s" if arm == "static" else "elapsed_s"
                ]
                records.append(
                    dict(
                        period=period,
                        round=i,
                        arm=arm,
                        elapsed_s=seconds,
                        saved_pct=100 * (1 - seconds / cfg["fixed12"]),
                        v_hits=sum(
                            r["inside"] for r in rows if r["key"] in cfg["volatile"]
                        ),
                        changed=" ".join(forecast["changed"]),
                        **metrics,
                    )
                )
                if period == "matched":
                    details.extend(dict(round=i, arm=arm, **r) for r in rows)
    csv_write(root / "windows.csv", records)
    csv_write(root / "waves.csv", details)
    result = {}
    for period in ("matched", "block", "all"):
        result[period] = {}
        for arm in arms:
            stats = summarize(
                [r for r in records if r["period"] == period and r["arm"] == arm]
            )
            result[period][arm] = stats
            print(
                period,
                arm,
                *(
                    round(stats[k], 4)
                    for k in ("mae", "volatile_coverage", "strict_pass", "saved_pct")
                ),
            )
    save(root / "summary.json", result)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if not (folder / "sealed.json").exists():
        seal(folder)
    score(folder)
