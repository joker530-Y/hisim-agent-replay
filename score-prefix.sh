#!/usr/bin/env bash
# Split feature processing and sealing from hardware scoring.
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "${1:-$(cat calibration/prefix.txt)}")
sha256sum -c --quiet "$out/inputs.sha256"
if [[ ! -f "$out/analysis.sha256" ]];then
    sha256sum prefix_{extract,model,export,report}.py score-prefix.sh test_prefix.py weighted_study.py budget_study.py risk_report.py > "$out/analysis.sha256"
fi
sha256sum -c --quiet "$out/analysis.sha256"
if [[ ! -f "$out/sealed.json" ]];then
    python3 prefix_extract.py "$out"
    python3 prefix_export.py "$out"
fi
for tag in short long; do
    if [[ ! -f "$out/$tag/hardware.sha256" ]]; then
        echo "Predictions sealed. Waiting for $tag hardware capture." >&2
        exit 1
    fi
    sha256sum -c --quiet "$out/$tag/hardware.sha256"
done
for mode in fresh previous;do
    python3 prefix_report.py "$out" "$mode"
done
sha256sum "$out"/{sealed,fresh,previous}.json "$out"/{fresh,previous}-{seeds,risk,waves}.csv > "$out/results.sha256"
