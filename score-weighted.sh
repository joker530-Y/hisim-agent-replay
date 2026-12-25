#!/usr/bin/env bash
# A completed blind split may be rescored without selecting new windows.
set -euo pipefail
cd "$(dirname "$0")"
root=$(realpath "${1:-$(cat calibration/weighted.txt)}")
sha256sum -c --quiet "$root/inputs.sha256"
if [[ -s "$root/analysis.sha256" ]]; then
    sha256sum -c --quiet "$root/analysis.sha256"
else
    sha256sum weighted_{export,study,resample}.py test_weighted.py > "$root/analysis.sha256"
fi
if [[ ! -e "$root/sealed.json" ]]; then
    python3 weighted_export.py "$root"
fi
if [[ ! -f "$root/gpu-success" ]];then
    echo "Predictions sealed. Awaiting successful hardware capture." >&2
    exit 1
fi
python3 weighted_study.py "$root"
python3 weighted_resample.py "$root" blind
sha256sum "$root"/{sealed,reference,summary,blind-resampling}.json "$root"/{seed,wave}-results.csv > "$root/results.sha256"
