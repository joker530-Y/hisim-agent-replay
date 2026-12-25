#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "${1:-$(cat calibration/prefix.txt)}")
sha256sum -c --quiet "$out"/{inputs,seal,results,analysis}.sha256
d="$out/sensitivity"
if [[ ! -d "$d" ]];then
    python3 prefix_sensitivity.py "$out" setup
    sha256sum prefix_sensitivity.py validate-prefix.sh "$d"/{plan,short,long}.json > "$d/lock.sha256"
fi
sha256sum -c --quiet "$d/lock.sha256"
if [[ ! -e "$d/hardware.sha256" ]];then
    bash risk-worker.sh "$d" gpu > "$d/gpu.log" 2>&1
    sha256sum "$d"/gpu/{done.json,trace.events,settings.json} "$d"/gpu/[AB]??/*.json > "$d/hardware.sha256"
fi
sha256sum -c --quiet "$d"/{lock,hardware}.sha256
python3 prefix_sensitivity.py "$out" score
