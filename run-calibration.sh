#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
home=${HISIM_HOME:-$HOME/modelscope_2027}
mkdir -p runs
out=$(mktemp -d "$PWD/runs/calibration-XXXXXX")
echo "$out"
git -C "$home/sglang" rev-parse HEAD > "$out/commit.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/device.csv"
export TRACE_OVERLAY=$(mktemp -d "$home/probe-XXXXXX")
echo "$TRACE_OVERLAY" > "$out/overlay"
python3 calibration/kv_probe.py "$home/sglang/python/sglang" "$TRACE_OVERLAY"
export RESET_REFRESH_PHASE=0
unset HISIM_CONFIG
modes=(full decode prefill)
if [[ $# == 1 ]]; then
    # Independent phase-controlled trial reuses only the fitted timing table.
    export RESET_REFRESH_PHASE=1
    cp "$1"/{training.json,bins.json,full-table.json} "$out/"
    python3 - "$1" "$out" <<'PY'
from fit4060 import *
src,dst=map(Path,sys.argv[1:])
cfg=load(src/'full.json')
cfg['predictor']['database_path']=str(dst/'full-table.json')
save(dst/'full.json',cfg)
(dst/'source.txt').write_text(str(src.resolve()))
PY
    modes=(full)
fi
read -r sim gpu alt < <(python3 - <<'PY'
import socket
sockets=[socket.socket() for _ in range(3)]
for s in sockets: s.bind(('127.0.0.1',0))
print(*(s.getsockname()[1] for s in sockets))
PY
)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" || true; done
}
trap cleanup EXIT
for k in gpu sim; do
    CACHE_EVENTS="$out/$k.events" bash serve-stress.sh "$k" "${!k}" 49152 > "$out/$k.log" 2>&1 &
    pids+=("$!")
done
for i in {1..300}; do
    for pid in "${pids[@]}"; do kill -0 "$pid"; done
    if grep -q 'server is fired up and ready' "$out/gpu.log" &&
       grep -q 'server is fired up and ready' "$out/sim.log"; then
        if [[ $RESET_REFRESH_PHASE == 0 ]]; then
            python3 profile4060.py "$out" "$gpu" | tee "$out/train.log"
            python3 fit4060.py "$out" "$home/sglang/tools/sglang-simulator/examples"
        fi
        if [[ $RESET_REFRESH_PHASE == 1 ]]; then
            (while [[ ! -s "$out/base/config.json" ]]; do sleep 1; done
             bash variant.sh "$out" full "$alt") &
            trial=$!
            pids+=("$trial")
        fi
        python3 -u stress.py "$out/base" "$sim" "$gpu" --levels 3 4 --repeats 2 | tee "$out/base.log"
        if [[ $RESET_REFRESH_PHASE == 1 ]]; then wait "$trial"; fi
        cleanup
        pids=()
        if [[ $RESET_REFRESH_PHASE == 0 ]]; then
            for mode in "${modes[@]}"; do bash variant.sh "$out" "$mode" "$alt"; done
        fi
        python3 - "$out" "${modes[@]}" <<'PY'
from audit4060 import *
report(Path(sys.argv[1]),['base',*sys.argv[2:]])
PY
        exit 0
    fi
    sleep 1
done
exit 1
