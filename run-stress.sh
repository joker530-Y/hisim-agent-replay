#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="${HISIM_HOME:-$HOME/modelscope_2027}"
capacity=${1:-49152}
repeat=${2:-2}
[[ "$capacity" =~ ^[1-9][0-9]*$ && "$repeat" =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p runs
out=$(mktemp -d "$PWD/runs/stress-$capacity-$(date +%Y%m%d-%H%M%S)-XXXX")
echo "$out"
git -C "$base/sglang" rev-parse HEAD > "$out/commit.txt"
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv > "$out/device.csv"
read -r sim gpu < <(python3 - <<'PY'
import socket
with socket.socket() as a, socket.socket() as b:
    for s in (a,b):
        s.bind(('127.0.0.1',0))
    print(a.getsockname()[1],b.getsockname()[1])
PY
)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" || true; done
}
trap cleanup EXIT
for backend in sim gpu; do
    bash serve-stress.sh "$backend" "${!backend}" "$capacity" > "$out/$backend.log" 2>&1 &
    pids+=("$!")
done
for i in {1..300}; do
    for pid in "${pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then tail -15 "$out"/{sim,gpu}.log; exit 1; fi
    done
    if grep -q 'server is fired up and ready' "$out/gpu.log" &&
        curl --noproxy '*' --max-time 2 -fs "http://127.0.0.1:$sim/model_info" >/dev/null; then
        python3 -u stress.py "$out/test" "$sim" "$gpu" --levels 3 4 --repeats "$repeat" | tee "$out/test.log"
        python3 stress_report.py "$out" --output "$out/paired.csv"
        exit 0
    fi
    sleep 1
done
echo 'Startup timeout' >&2
exit 1
