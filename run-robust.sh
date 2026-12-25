#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
home=${HISIM_HOME:-$HOME/modelscope_2027}
if [[ $# == 0 ]]; then
    out=$(mktemp -d "$PWD/runs/robust-XXXXXX")
    echo "$out" > calibration/robust.txt
else
    out=$(realpath "$1")
fi
echo "$out"
exec 8>"$out/lock"
flock -n 8
m=$(cat calibration/matrix.txt)
if [[ ! -e "$out/inputs.sha256" ]];then
    sha256sum -c --quiet "$m"/{inputs,analysis,artifacts,probability}.sha256
    git -C "$home/sglang" rev-parse HEAD > "$out/commit.txt"
    cmp "$out/commit.txt" "$m/commit.txt"
    nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
    python3 robust_plan.py "$out" "$m"
    sha256sum robust_plan.py run-robust.sh "$m"/{inputs,analysis}.sha256 "$out"/{schedule,protocol.json,commit.txt,probability.sha256,feedback.json,full-table.json,config.json,frozen-probability.tar.gz} "$out"/r*/manifest.json data/{events.jsonl,index.json} > "$out/inputs.sha256"
fi
sha256sum -c --quiet "$out"/{inputs,probability}.sha256 "$m"/{inputs,analysis}.sha256
cmp "$out/commit.txt" <(git -C "$home/sglang" rev-parse HEAD)
git -C "$home/sglang" diff --quiet HEAD -- python tools/sglang-simulator
export STEP_MODEL="$out/feedback.json" RESET_REFRESH_PHASE=1 HISIM_CONFIG="$out/config.json"
export TRACE_OVERLAY=$(mktemp -d "$home/matrix-XXXXXX")
python3 matrix_probe.py "$home/sglang/python/sglang" "$TRACE_OVERLAY"
pids=()
cleanup(){
    for pid in "${pids[@]}";do kill -TERM "$pid" 2>/dev/null || true;done
    for pid in "${pids[@]}";do wait "$pid" || true;done
    pids=()
}
trap cleanup EXIT
while read -r group policy cap config;do
    dir="$out/$group/$policy/$cap"
    if [[ -f "$dir/complete.sha256" ]];then
        sha256sum -c --quiet "$dir/complete.sha256"
        continue
    fi
    if [[ -d "$dir" ]]; then
        backup=$(mktemp -d "$out/partial-XXXXXX")
        mv "$dir" "$backup/"
    fi
    mkdir -p "$dir"
    date -Is;echo "$group $policy $cap $config"
    read -r gpu sim < <(python3 - <<'PY'
import socket
with socket.socket() as a,socket.socket() as b:
    for s in (a,b):s.bind(('127.0.0.1',0))
    print(a.getsockname()[1],b.getsockname()[1])
PY
)
    for k in gpu sim; do
        CACHE_EVENTS="$dir/$k.events" bash serve-matrix.sh "$k" "${!k}" "$cap" "$policy" "$config" < /dev/null > "$dir/$k.log" 2>&1 &
        pids+=("$!")
    done
    for i in {1..300};do
        for pid in "${pids[@]}";do kill -0 "$pid";done
        if grep -qs 'server is fired up and ready' "$dir/gpu.log" &&
           grep -qs 'server is fired up and ready' "$dir/sim.log"; then break;fi
        sleep 1
    done
    python3 -u matrix_trial.py capture "$dir" "$gpu" "$sim" | tee "$dir/progress.log"
    grep -q 'RTX4060 step model active True' "$dir/sim.log"
    cleanup
    sha256sum -c --quiet "$out/inputs.sha256" "$m"/{inputs,analysis}.sha256
    sha256sum "$dir"/*.json "$dir"/*.events "$dir"/A1/*.json "$dir"/*.log > "$dir/seal.tmp"
    mv "$dir/seal.tmp" "$dir/complete.sha256"
done < "$out/schedule"
sha256sum -c --quiet "$out/probability.sha256"
sha256sum "$out"/r*/*/*/complete.sha256 > "$out/captures.sha256"
test "$(wc -l < "$out/captures.sha256")" -eq 72
date -Is
python3 robust_score.py "$out"
