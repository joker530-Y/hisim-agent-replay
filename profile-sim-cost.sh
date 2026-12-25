#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
home=${HISIM_HOME:-$HOME/modelscope_2027}
out=$(realpath "$1")/cost
mkdir "$out"
export TRACE_OVERLAY=$(mktemp -d "$home/overhead-XXXXXX")
python3 calibration/kv_probe.py "$home/sglang/python/sglang" "$TRACE_OVERLAY"
export RESET_REFRESH_PHASE=1
export HISIM_CONFIG="$PWD/runs/calibration-nXX5/full.json"
port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
CACHE_EVENTS="$out/sim.events" bash serve-stress.sh sim "$port" 49152 > "$out/sim.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..240};do
    kill -0 "$pid"
    if grep -qs 'server is fired up and ready' "$out/sim.log"; then
        python3 profile4060.py "$out" "$port"
        exit
    fi
    sleep 1
done
exit 1
