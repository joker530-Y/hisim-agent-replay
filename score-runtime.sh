#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(realpath "${1:-$(cat calibration/runtime.txt)}")
sha256sum -c --quiet "$root/inputs.sha256"
if [[ ! -e "$root/analysis.sha256" ]]; then
    sha256sum runtime_{export,report}.py score-runtime.sh test_runtime.py weighted_study.py budget_study.py prefix_report.py > "$root/analysis.sha256"
fi
sha256sum -c --quiet "$root/analysis.sha256"
if [[ ! -f "$root/sealed.json" ]];then
    python3 runtime_export.py "$root"
    sha256sum "$root/sealed.json" > "$root/seal.sha256"
fi
sha256sum -c --quiet "$root/seal.sha256"
for f in "$root"/*/hardware.sha256;do sha256sum -c --quiet "$f";done
python3 runtime_report.py "$root"
sha256sum "$root"/{summary.json,probes.csv,waves.csv,windows.csv,step-errors.csv,short-labels.json,long-labels.json} > "$root/results.sha256"
