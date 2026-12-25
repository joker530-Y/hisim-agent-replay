#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src="$PWD/runs/risk-TPTGWm"
sha256sum -c "$src/inputs.sha256"
out=$(mktemp -d "$PWD/runs/budget-XXXXXX")
echo "$out"
echo "$out" > calibration/budget.txt
python3 - "$src" "$out" <<'PY'
import shutil
import sys
from pathlib import Path
from blind_trial import check
from fit4060 import load,save
src,out=map(Path,sys.argv[1:])
plan=load(src/'plan.json')
check(Path(plan['source']))
plan['workers']=[404,505,606]
plan['budgets']=[3,5,12]
plan['evaluation_root']=str(src)
plan['rule']='First n paired A+B trajectories by numeric ID. Median, empirical central 90 percent without calibration. MAE < 1 pp and coverage >= 90%.'
plan.pop('calibration')
save(out/'plan.json',plan)
shutil.copyfile(src/'profile.json',out/'profile.json')
PY
sha256sum calibration/jitter.py calibration/step_cost.py risk_run.py risk-worker.sh risk_model.py "$out"/{plan,profile}.json > "$out/inputs.sha256"
pids=()
for label in 404 505 606;do
    bash risk-worker.sh "$out" "$label" > "$out/$label.log" 2>&1 &
    pids+=("$!")
    sleep 4
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
if [[ $rc != 0 ]];then exit 1;fi
sha256sum -c "$out/inputs.sha256"
python3 budget_study.py "$out"
