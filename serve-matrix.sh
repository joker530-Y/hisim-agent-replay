#!/usr/bin/env bash
set -euo pipefail
base="${HISIM_HOME:-$HOME/modelscope_2027}"
cd "$base/sglang"
export PYTHONPATH="$PWD/python:$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MAX_JOBS=2 NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
unset SGLANG_USE_CPU_ENGINE SGLANG_SIMULATOR_BOOTSTRAP SGLANG_SIMULATOR_CONFIG_PATH
if [[ "$1" == sim ]]; then
    source "$base/.venv/bin/activate"
    export PYTHONPATH="$PWD/tools/sglang-simulator/src:$PYTHONPATH:$PWD/python/sglang/kernels/aot/python"
    export CUDA_VISIBLE_DEVICES="" SGLANG_USE_CPU_ENGINE=1 SGLANG_SIMULATOR_OUTPUT_MODE=BLOCKING
    export SGLANG_SIMULATOR_CONFIG_PATH="${HISIM_CONFIG:-$PWD/tools/sglang-simulator/examples/sim_configs/replay.json}"
    export SGLANG_SIMULATOR_OUTPUT_DIR="$(mktemp -d "$base/stress-XXXXXX")"
    engine=(sglang_simulator.simulation.sglang.launch_server --skip-server-warmup)
else
    source "$base/gpu/bin/activate"
    export CUDA_VISIBLE_DEVICES=0
    engine=(sglang.launch_server --device cuda --attention-backend triton --disable-prefill-cuda-graph --disable-decode-cuda-graph --mem-fraction-static 0.52)
fi
if [[ -n "${CACHE_EVENTS:-}" ]]; then
    export PYTHONPATH="${TRACE_OVERLAY:?missing overlay}:$PYTHONPATH"
fi
exec python -m "${engine[@]}" --model-path "$base/Qwen2.5-0.5B" --host 127.0.0.1 --port "$2" \
 --dtype bfloat16 --sampling-backend pytorch --disable-overlap-schedule --max-running-requests 4 \
 --page-size 1 --context-length 32768 --max-total-tokens "$3" --radix-eviction-policy "$4" --radix-eviction-policy-config "$5" \
 --chunked-prefill-size 2048 --random-seed 32 --enable-metrics
