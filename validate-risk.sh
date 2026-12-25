#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "$1")
sha256sum -c "$out/inputs.sha256"
python3 - "$out" <<'PY'
from pathlib import Path
from blind_trial import check
from fit4060 import save,load
import sys
out=Path(sys.argv[1])
check(Path(load(out/'plan.json')['source']))
if (out/'gpu').exists() or (out/'protocol.json').exists():raise FileExistsError('fresh validation required')
save(out/'protocol.json',dict(primary='combined',prediction='joint wave median',error='equal-weight mean absolute hit-rate error in pp',target_pp=1.0,interval='central 90 percent discrete + leave-one-repeat-out residual calibration',validation='3 new RTX 4060 repeats of each of A and B, 10 waves each',calibration='A1-A3 B1-B3',prior_weight=1,per_gpu_weight=1))
PY
sha256sum risk_model.py risk_report.py validate-risk.sh "$out/protocol.json" > "$out/locked.sha256"
for i in {1..240};do
    if [[ -s "$out/base/done.json" ]];then break;fi
    sleep 5
done
test -s "$out/base/done.json"
sha256sum -c "$out/locked.sha256"
bash risk-worker.sh "$out" gpu > "$out/gpu.log" 2>&1
