#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "$0")" && pwd)"
base="${HISIM_HOME:-$HOME/modelscope_2027}"
source "$base/.venv/bin/activate"
cd "$base/sglang"
export PYTHONPATH="$PWD/tools/sglang-simulator/src:$PWD/python:$PWD/python/sglang/kernels/aot/python:$PWD"
export CUDA_VISIBLE_DEVICES="" SGLANG_USE_CPU_ENGINE=1 OMP_NUM_THREADS=2
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MALLOC_ARENA_MAX=2 MAX_JOBS=1
export HF_HUB_OFFLINE=1 TORCH_EXTENSIONS_DIR="$base/torch-extensions"
testfile=tools/sglang-simulator/test/test_simulation_cache_hit_ratio.py
mkdir -p "$project/runs"
out=$(mktemp -d "$project/runs/hisim-$(date +%Y%m%d-%H%M%S)-XXXX")
tmp=$(mktemp -d "$base/run-XXXXXX")
echo "Results: $out"
{
    git rev-parse HEAD
    git status --short
    python -V
    python -m pytest -vs --basetemp="$tmp/pytest" "$testfile::test_repeated_sharegpt_cache_hits"
    cp "$tmp"/pytest/test_repeated_sharegpt_cache_h*0/output/*.json* "$out/"
    python - "$out/metrics.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    m = json.load(f)
print(f"Input: {m['total_input']}, new: {m['total_new_input']}, device hit: {m['kv_cache_device_hit_ratio']:.1%}")
PY
} 2>&1 | tee "$out/pytest.log"
