#!/usr/bin/env bash
set -euo pipefail
out=$1
mode=$2
port=$3
export TRACE_OVERLAY=$(cat "$out/overlay")
CACHE_EVENTS="$out/$mode.events" HISIM_CONFIG="$out/$mode.json" \
    bash serve-stress.sh sim "$port" 49152 > "$out/$mode.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..180}; do
    kill -0 "$pid"
    if [[ -f "$out/$mode.log" ]] && grep -q 'server is fired up and ready' "$out/$mode.log"; then
        python3 replay_variant.py "$out" "$mode" "$port" | tee "$out/$mode-run.log"
        exit 0
    fi
    sleep 1
done
exit 1
