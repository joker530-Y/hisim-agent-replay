#!/usr/bin/env bash
# Start an isolated loopback server, compare, then free its VRAM.
set -euo pipefail
cd "$(dirname "$0")"
base="${HISIM_HOME:-$HOME/modelscope_2027}"
export SGLANG_SHA="$(git -C "$base/sglang" rev-parse HEAD)"
id="${1:-6a66ece7/16}"
mkdir -p runs
run=$(mktemp -d "$PWD/runs/pair-$(date +%Y%m%d-%H%M%S)-XXXX")
echo "Results: $run"
bash run-weka.sh --id "$id" --capacity 20480 --model "$base/Qwen2.5-0.5B" > "$run/simulator.log" 2>&1
cpu=$(head -1 "$run/simulator.log")
export PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
bash serve-gpu.sh > "$run/server.log" 2>&1 &
server=$!
cleanup() {
    kill -TERM "$server" 2>/dev/null || true
    wait "$server" || true
}
trap cleanup EXIT
for i in {1..300}; do
    if ! kill -0 "$server" 2>/dev/null; then tail -25 "$run/server.log"; exit 1; fi
    if grep -q 'server is fired up and ready' "$run/server.log" && curl --noproxy '*' --max-time 2 -fs "http://127.0.0.1:$PORT/model_info" >/dev/null; then
        python3 compare_gpu.py "$cpu" "$run/gpu" --port "$PORT" | tee "$run/result.log"
        exit 0
    fi
    sleep 1
done
echo "Server startup timed out" >&2
exit 1
