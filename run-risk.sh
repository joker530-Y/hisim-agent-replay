#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src="$PWD/runs/blind-TWoSyD"
out=$(mktemp -d "$PWD/runs/risk-XXXXXX")
echo "$out" > calibration/risk.txt
echo "$out"
python3 risk_run.py setup "$src" "$out"
sha256sum calibration/jitter.py risk_run.py risk-worker.sh "$out"/{plan,profile}.json > "$out/inputs.sha256"
pids=()
for label in 101 202 303;do
    bash risk-worker.sh "$out" "$label" > "$out/$label.log" 2>&1 &
    pids+=("$!")
    sleep 4
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1;done
exit "$rc"
