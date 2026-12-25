#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  new)
    root=$(mktemp -d "$PWD/runs/complex-XXXXXX")
    echo "$root"
    python3 -u complex_trial.py "$root" prepare sim gpu 2>&1 | tee "$root/trial.log"
    python3 complex_score.py "$root"
    python3 complex_evidence.py "$root"
    ;;
  resume)
    root="$(realpath "${2:?trial folder}")"
    python3 -u complex_trial.py "$root" sim gpu 2>&1 | tee -a "$root/trial.log"
    python3 complex_score.py "$root"
    python3 complex_evidence.py "$root"
    ;;
  chat)
    base="${HISIM_HOME:-$HOME/modelscope_2027}"
    root="$(realpath "${2:?trial folder}")"
    export CUDA_VISIBLE_DEVICES="" SGLANG_USE_CPU_ENGINE=1
    PYTHONPATH="$base/sglang/python:$base/sglang:$base/sglang/python/sglang/kernels/aot/python" "$base/.venv/bin/python" complex_agentic.py complex_example.json --check-official --output 8 | tee "$root/loader.log"
    unset CACHE_EVENTS TRACE_OVERLAY STEP_MODEL
    export HISIM_CONFIG="$root/config.json"
    port=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
    bash serve-matrix.sh sim "$port" 49152 lru '{}' > "$root/chat-server.log" 2>&1 &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
    for i in {1..300}; do
        kill -0 "$pid"
        if grep -q 'server is fired up and ready' "$root/chat-server.log"; then
            python3 complex_agentic.py complex_example.json --output 8 --port "$port" --out "$root/chat.json"
            python3 - "$root/chat.json" <<'PY'
import sys,json
data=json.load(open(sys.argv[1]))
rows=data["timeline"]
assert [r["messages_sent"] for r in rows]==[2,4,1,3,1]
assert all(r["prompt"]>0 and r["output"]>0 for r in rows)
assert data["peak"]==2
print("HiSim CPU chat OK",len(rows),data["peak"])
PY
            exit
        fi
        sleep 1
    done
    exit 1
    ;;
  *) echo "Usage: bash run-complex.sh new | resume DIR | chat DIR";exit 2;;
esac
