#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src="$PWD/runs/holdout-GXn6ln"
if [[ $# == 0 ]]; then
    exp=$(mktemp -d "$PWD/runs/eviction-XXXXXX")
    echo "$exp"
    mkdir "$exp/repeat"
    cp "$src/manifest.json" "$exp/repeat/"
    PREFIX_REPLAY=1 bash run-holdout.sh "$exp/repeat" > "$exp/repeat.log" 2>&1
    bash profile-sim-cost.sh "$exp" > "$exp/cost.log" 2>&1
    python3 fit_eviction.py "$exp"
    mkdir "$exp/validation"
    STEP_MODEL="$exp/model.json" bash profile-sim-cost.sh "$exp/validation" > "$exp/validation.log" 2>&1
else
    exp=$(realpath "$1")
fi
cmp "$src/manifest.json" "$exp/repeat/manifest.json"
python3 - "$exp" <<'PY'
from pathlib import Path
import sys
from fit4060 import load
from holdout_report import verify
p=Path(sys.argv[1])/'repeat'
for cap,n in [('49152',6),('81920',9)]:
    verify(p/cap,load(p/'manifest.json'),{},[],limit=n)
PY
mkdir "$exp/paired"
cp "$src/manifest.json" "$exp/paired/"
STEP_MODEL="$exp/model.json" bash run-holdout.sh "$exp/paired" > "$exp/paired.log" 2>&1
python3 fit_eviction.py "$exp" --feedback
bash run-feedback.sh "$exp" > "$exp/feedback.log" 2>&1
python3 eviction_report.py "$exp" > "$exp/analysis.log"
