#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "${1:-$(cat calibration/branch.txt)}")
case "${2:-cpu}" in
  cpu)
    bash run-branch.sh "$out" cpu
    python3 branch_guard.py "$out/blind" predict
    date -Is
    ;;
  hardware)
    sha256sum -c --quiet "$out/blind/guard.sha256"
    bash run-branch.sh "$out" hardware
    ;;
  score)
    bash run-branch.sh "$out" score
    python3 branch_guard.py "$out/blind" score
    ;;
  all)
    for step in cpu hardware score;do bash run-branch-blind.sh "$out" "$step";done
    ;;
  *) exit 2 ;;
esac
