#!/usr/bin/env bash
# Reuse sealed captures after interruption. No target GPU process or output in cpu mode.
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "${1:-$(cat calibration/branch.txt)}")
mode=${2:-cpu}
sha256sum -c --quiet "$out"/{base,sim,split,freeze}.sha256
case "$mode" in
  cpu)
    export CUDA_VISIBLE_DEVICES=""
    python3 -u branch_sim.py "$out" blind
    python3 branch_predict.py "$out" blind
    python3 -u branch_refine.py "$out" blind
    python3 branch_finalize.py "$out" blind
    ;;
  hardware)
    sha256sum -c --quiet "$out/blind/final.sha256"
    python3 -u branch_capture.py "$out" blind
    ;;
  score)
    python3 branch_score.py "$out" blind
    python3 branch_validate.py "$out" blind
    ;;
  all)
    for step in cpu hardware score; do bash run-branch.sh "$out" "$step"; done
    ;;
  *) exit 2 ;;
esac
