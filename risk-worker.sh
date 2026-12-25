#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "$1")
label=$2
src=$(python3 -c 'import sys,json;print(json.load(open(sys.argv[1]))["source"])' "$out/plan.json")
home=${HISIM_HOME:-$HOME/modelscope_2027}
dir="$out/$label"
mkdir "$dir"
export TRACE_OVERLAY=$(mktemp -d "$home/risk-XXXXXX")
export CACHE_EVENTS="$dir/trace.events" RESET_REFRESH_PHASE=1
backend=sim
unset STEP_MODEL MC_SEED SERVICE_PROFILE
if [[ $label == gpu ]]; then
    backend=gpu
else
    export STEP_MODEL="$src/feedback.json" HISIM_CONFIG="$src/config.json"
fi
python3 calibration/kv_probe.py "$home/sglang/python/sglang" "$TRACE_OVERLAY"
if [[ $label != gpu && $label != base ]]; then
    export MC_SEED="$label" SERVICE_PROFILE="$out/profile.json"
    cp calibration/jitter.py "$TRACE_OVERLAY/jitter.py"
    cat >> "$TRACE_OVERLAY/step_cost.py" <<'PY'
import sys
from jitter import activate
activate(sys.modules[__name__])
PY
fi
port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
bash serve-stress.sh "$backend" "$port" 81920 > "$dir/server.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..300};do
    kill -0 "$pid"
    if grep -qs 'server is fired up and ready' "$dir/server.log";then break;fi
    sleep 1
done
python3 -u risk_run.py "$dir" "$port" "$label" > "$dir/progress.log"
if [[ $label != gpu ]];then grep -q 'RTX4060 step model active True' "$dir/server.log";fi
if [[ $label != gpu && $label != base ]];then grep -q "Block jitter enabled $label" "$dir/server.log";fi
