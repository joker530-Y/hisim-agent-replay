#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
home=${HISIM_HOME:-$HOME/modelscope_2027}
if [[ $# == 0 ]]; then
    out=$(mktemp -d "$PWD/runs/holdout-XXXXXX")
    python3 holdout.py "$out/manifest.json"
else
    out=$(realpath "$1")
fi
echo "$out"
if [[ -n ${STEP_MODEL:-} ]]; then
    cp "$STEP_MODEL" "$out/step-model.json"
    export STEP_MODEL="$out/step-model.json"
fi
export TRACE_OVERLAY=$(mktemp -d "$home/holdout-XXXXXX")
python3 calibration/kv_probe.py "$home/sglang/python/sglang" "$TRACE_OVERLAY"
export RESET_REFRESH_PHASE=1
export HISIM_CONFIG="$out/config.json"
python3 - "$out" <<'PY'
from fit4060 import load, save
from pathlib import Path
import sys
from shutil import copyfile
import os
src=Path(os.environ.get('TIMING_SOURCE','runs/calibration-nXX5'))
dst=Path(sys.argv[1])
cfg=load(src/'full.json')
copyfile(src/'full-table.json',dst/'full-table.json')
cfg['predictor']['database_path']=str(dst/'full-table.json')
save(dst/'config.json',cfg)
PY
git -C "$home/sglang" rev-parse HEAD > "$out/commit.txt"
sha256sum "$out"/{manifest,full-table}.json > "$out/hashes"
if [[ -n ${STEP_MODEL:-} ]]; then sha256sum "$STEP_MODEL" >> "$out/hashes"; fi
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
pids=()
cleanup(){
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" || true; done
    pids=()
}
trap cleanup EXIT
caps=(49152 81920 114688)
if [[ ${PREFIX_REPLAY:-0} == 1 ]]; then caps=(49152 81920); fi
for cap in "${caps[@]}"; do
    dir="$out/$cap"
    mkdir "$dir"
    read -r gpu sim control < <(python3 - <<'PY'
import socket
with socket.socket() as a,socket.socket() as b,socket.socket() as c:
    for s in (a,b,c):s.bind(('127.0.0.1',0))
    print(*(s.getsockname()[1] for s in (a,b,c)))
PY
)
    for k in gpu sim; do
        CACHE_EVENTS="$dir/$k.events" bash serve-stress.sh "$k" "${!k}" "$cap" > "$dir/$k.log" 2>&1 &
        pids+=("$!")
    done
    extra=()
    if [[ -n ${STEP_MODEL:-} ]]; then
        STEP_MODEL='' CACHE_EVENTS="$dir/control.events" bash serve-stress.sh sim "$control" "$cap" > "$dir/control.log" 2>&1 &
        pids+=("$!")
        extra=("$control")
    fi
    for i in {1..300}; do
        for pid in "${pids[@]}"; do kill -0 "$pid"; done
        if grep -qs 'server is fired up and ready' "$dir/gpu.log" &&
           grep -qs 'server is fired up and ready' "$dir/sim.log" &&
           { [[ -z ${STEP_MODEL:-} ]] || grep -qs 'server is fired up and ready' "$dir/control.log"; }; then
           break
        fi
        sleep 1
    done
    limit=11
    if [[ ${PREFIX_REPLAY:-0} == 1 ]]; then
        if [[ $cap == 49152 ]]; then limit=6; else limit=9; fi
    fi
    python3 -u holdout_run.py "$dir" "$gpu" "$sim" "$limit" "${extra[@]}"
    if [[ -n ${STEP_MODEL:-} ]]; then
        grep -q 'RTX4060 step model active' "$dir/sim.log"
        if grep -q 'RTX4060 step model active' "$dir/control.log"; then exit 1; fi
    fi
    cleanup
done
if [[ ${PREFIX_REPLAY:-0} != 1 ]]; then python3 holdout_report.py "$out"; fi
