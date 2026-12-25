#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exp=$(realpath "$1")
out="$exp/feedback"
home=${HISIM_HOME:-$HOME/modelscope_2027}
mkdir "$out"
cp "$exp/paired/manifest.json" "$exp/paired/full-table.json" "$exp/feedback.json" "$out/"
sha256sum "$out"/*.json > "$out/hashes"
export STEP_MODEL="$out/feedback.json"
export TRACE_OVERLAY=$(mktemp -d "$home/feedback-XXXXXX")
export RESET_REFRESH_PHASE=1 HISIM_CONFIG="$exp/paired/config.json"
python3 calibration/kv_probe.py "$home/sglang/python/sglang" "$TRACE_OVERLAY"
for cap in 49152 81920 114688; do
    dir="$out/$cap"
    mkdir "$dir"
    port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
    CACHE_EVENTS="$dir/sim.events" bash serve-stress.sh sim "$port" "$cap" > "$dir/sim.log" 2>&1 &
    pid=$!
    cleanup(){ kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; }
    trap cleanup EXIT
    for i in {1..240}; do
        kill -0 "$pid"
        if grep -qs 'server is fired up and ready' "$dir/sim.log"; then break; fi
        sleep 1
    done
    python3 -u feedback_replay.py "$dir" "$port"
    grep -q 'RTX4060 step model active True' "$dir/sim.log"
    cleanup
    trap - EXIT
done
python3 feedback_score.py "$exp"
