#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "$1")
sha256sum -c "$out/inputs.sha256"
sha256sum -c "$out/locked.sha256"
for label in 101 202 303 base; do test -s "$out/$label/done.json";done
python3 risk_model.py "$out"
sha256sum "$out/predictions.json" > "$out/prediction.sha256"
test -s "$out/gpu/done.json"
python3 risk_report.py "$out"
