#!/usr/bin/env bash
# Launch Monte Carlo and deterministic services. Validate once the baseline is done.
set -euo pipefail
cd "$(dirname "$0")"
coproc MC { bash run-risk.sh; }
mc_pid=$MC_PID
read -r out <&"${MC[0]}"
echo "$out"
while [[ ! -s "$out/inputs.sha256" ]]; do kill -0 "$mc_pid"; sleep 1; done
bash risk-worker.sh "$out" base > "$out/base.log" 2>&1 &
base_pid=$!
bash validate-risk.sh "$out" > "$out/validate.log" 2>&1 &
validation_pid=$!
wait "$base_pid"
wait "$mc_pid"
wait "$validation_pid"
bash score-risk.sh "$out"
python3 risk_export.py "$out"
