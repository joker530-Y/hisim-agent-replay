#!/usr/bin/env bash
set -euo pipefail
base="${HISIM_HOME:-$HOME/modelscope_2027}"
source "$base/gpu/bin/activate"
cd "$base/sglang"
export PYTHONPATH="$PWD/python:$PWD"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MAX_JOBS=2
unset SGLANG_USE_CPU_ENGINE SGLANG_SIMULATOR_CONFIG_PATH SGLANG_SIMULATOR_BOOTSTRAP
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
exec python -m sglang.launch_server --model-path "$base/Qwen2.5-0.5B" \
  --host 127.0.0.1 --port "${PORT:-31632}" --device cuda --dtype bfloat16 \
  --attention-backend triton --sampling-backend pytorch \
  --disable-prefill-cuda-graph --disable-decode-cuda-graph \
  --disable-overlap-schedule --max-running-requests 1 --page-size 1 \
  --mem-fraction-static 0.46 --context-length 20480 --max-total-tokens 20480 \
  --radix-eviction-policy lru --chunked-prefill-size 2048 --random-seed 32
