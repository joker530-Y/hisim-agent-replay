"""Render a self-refreshing local dashboard using only the trial's public counters."""

import argparse
import json
import time
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from statistics import mean


def render(root):
    protocol = json.loads((root / "protocol.json").read_text())
    size = len(protocol["cases"])
    pools = {
        "sim": size * protocol["cpu"]["natural"],
        "gpu": size * protocol["gpu"]["natural"],
    }
    counts = {}
    seconds = {}
    current = ""
    newest = (root / "protocol.json").stat().st_mtime
    for phase in pools:
        files = list((root / phase).glob("natural/*/*/*/*/sealed.json"))
        counts[phase] = len(files)
        latest = sorted(files, key=lambda p: p.stat().st_mtime)[-30:]
        if latest:
            seconds[phase] = mean(
                json.loads(f.with_name("audit.json").read_text())["seconds"]
                for f in latest
            )
            newest = max(newest, latest[-1].stat().st_mtime)
    for name in ("sim.log", "run.log"):
        log = root / name
        if not log.exists():
            continue
        newest = max(newest, log.stat().st_mtime)
        for line in log.read_text(errors="replace").splitlines():
            if line.endswith(" start"):
                phase, _, i, t, p, cap = line.split()[1].split("/")
                current = f"{t} / {p.upper()} / {cap} · 第 {i} 轮"
    done = (root / "summary.json").exists()
    stalled = time.time() - newest > 900
    total = sum(pools.values())
    n = sum(counts.values())
    left = sum(
        (pools[k] - counts[k]) * seconds.get(k, seconds.get("sim", 90) * 1.05)
        for k in pools
    )
    title = (
        "正在采集 CPU 回放"
        if counts["sim"] < pools["sim"]
        else "正在封存预测或复测 GPU"
    )
    if counts["gpu"]:
        title = "正在复测 RTX 4060"
    if n == total:
        title = "正在审计与评分"
    if stalled:
        title = "15 分钟未更新，请检查日志"
    if done:
        title = "评分完成"
    bars = ""
    for k, label in [("sim", "CPU 仿真"), ("gpu", "真机复测")]:
        bars += f'<section><b>{label}</b><span>{counts[k]} / {pools[k]}</span><progress max="{pools[k]}" value="{counts[k]}"></progress></section>'
    now = datetime.now().astimezone()
    status = (
        "评分完成，详见实验目录下的 summary.json"
        if done
        else "最近启动的组合　" + escape(current)
    )
    eta = (
        ""
        if done or stalled
        else f"估计剩余 {left / 3600:.1f} 小时 · 预计 {now + timedelta(seconds=left):%m-%d %H:%M %Z} 完成采集"
    )
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="60"><title>HiSim 实验进度</title>
<style>body{{font:16px/1.7 system-ui;background:#101b29;color:#f1f6fa;margin:10vh auto;max-width:760px;padding:0 5vw}}small,p{{color:#afc2d4}}h1{{font-size:clamp(24px,5vw,36px);margin:8px 0}}strong{{font-size:42px;color:#7ae4c6}}section{{margin:22px 0}}span{{float:right}}progress{{width:100%;height:18px;accent-color:#72dbc1}}aside{{background:#182b3d;border-radius:12px;padding:14px 22px}}p{{margin:4px 0}}</style>
<small>HiSim · 49,152 token · 跨负载回归</small><h1>{title}</h1>
<strong>{100 * n / total:.1f}%</strong>　已封存 {n} / {total} 次
{bars}<aside>{status}<p>{eta}</p></aside>
<p>最近刷新 {now:%Y-%m-%d %H:%M:%S %Z} · 每分钟自动刷新</p>
<small>预计时间按最近 30 次采集耗时计算。未采集真机时使用 CPU 耗时估算。最终结果以封存文件为准。</small></html>"""
    target = root / "progress.html"
    tmp = target.with_suffix(".new")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(target)
    return done or stalled


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    while True:
        try:
            if render(args.root) or not args.watch:
                break
        except (OSError, json.JSONDecodeError):
            if not args.watch:
                raise
        time.sleep(60)
