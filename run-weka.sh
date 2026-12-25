#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "$0")" && pwd)"
base="${HISIM_HOME:-$HOME/modelscope_2027}"
source "$base/.venv/bin/activate"
cd "$base/sglang"
export SGLANG_SRC="$PWD" SGLANG_SHA="$(git rev-parse HEAD)"
export PYTHONPATH="$PWD/tools/sglang-simulator/src:$PWD/python:$PWD/python/sglang/kernels/aot/python:$PWD"
export CUDA_VISIBLE_DEVICES="" SGLANG_USE_CPU_ENGINE=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 MAX_JOBS=1 MALLOC_ARENA_MAX=2
mkdir -p "$project/runs"
WEKA_RUN=$(mktemp -d "$project/runs/weka-$(date +%Y%m%d-%H%M%S)-XXXX")
WEKA_TMP=$(mktemp -d "$base/weka-XXXXXX")
export WEKA_RUN WEKA_TMP
echo "$WEKA_RUN"
cd "$project"
python -u replay_weka.py "$@" 2>&1 | tee "$WEKA_RUN/replay.log"