#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
home=${HISIM_HOME:-$HOME/modelscope_2027}
out=$(mktemp -d "$PWD/runs/blind-XXXXXX")
echo "$out"
echo "$out" > calibration/blind.txt
git -C "$home/sglang" rev-parse HEAD > "$out/commit.txt"
cmp "$out/commit.txt" runs/eviction-b2YFin/paired/commit.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
python3 blind_trial.py freeze "$out"
export STEP_MODEL="$out/feedback.json" RESET_REFRESH_PHASE=1 HISIM_CONFIG="$out/config.json"
export TRACE_OVERLAY=$(mktemp -d "$home/blind-XXXXXX")
python3 calibration/kv_probe.py "$home/sglang/python/sglang" "$TRACE_OVERLAY"
pids=()
cleanup(){
    for pid in "${pids[@]}";do kill -TERM "$pid" 2>/dev/null || true;done
    for pid in "${pids[@]}";do wait "$pid" || true;done
    pids=()
}
trap cleanup EXIT
for cap in 49152 81920 114688;do
    dir="$out/$cap"
    mkdir "$dir"
    read -r gpu sim < <(python3 - <<'PY'
import socket
with socket.socket() as a,socket.socket() as b:
    for s in (a,b):s.bind(('127.0.0.1',0))
    print(a.getsockname()[1],b.getsockname()[1])
PY
)
    for k in gpu sim; do
        CACHE_EVENTS="$dir/$k.events" bash serve-stress.sh "$k" "${!k}" "$cap" > "$dir/$k.log" 2>&1 &
        pids+=("$!")
    done
    for i in {1..300};do
        for pid in "${pids[@]}";do kill -0 "$pid";done
        if grep -qs 'server is fired up and ready' "$dir/gpu.log" &&
           grep -qs 'server is fired up and ready' "$dir/sim.log"; then break;fi
        sleep 1
    done
    python3 -u blind_trial.py "$dir" "$gpu" "$sim" | tee "$dir/progress.log"
    grep -q 'RTX4060 step model active True' "$dir/sim.log"
    cleanup
done
python3 blind_report.py "$out"
