#!/usr/bin/env bash
# CPU-only. Each argument is the first of three seeds spaced by 101.
set -euo pipefail
cd "$(dirname "$0")"
src="$PWD/runs/risk-TPTGWm"
sha256sum --check --quiet "$src/inputs.sha256"
root=$(mktemp -d "$PWD/runs/adaptive-XXXXXX")
echo "$root"
echo "$root" > calibration/adaptive.txt
if ! (($#));then set -- 707;fi
python3 - "$root" "$src" "$@" <<'PY'
from pathlib import Path
from fit4060 import load,save
from blind_trial import check
import sys,shutil
root,src=map(Path,sys.argv[1:3])
plan=load(src/'plan.json')
check(Path(plan['source']))
seeds=list(map(int,sys.argv[3:]))
if min(seeds)<1 or len({x+i*101 for x in seeds for i in range(3)})!=3*len(seeds):
    raise ValueError("seeds must be positive and disjoint")
save(root/'seeds.json',seeds)
for first in seeds:
    out=root/str(first)
    out.mkdir()
    save(out/'plan.json',dict(source=plan['source'],workers=[first+i*101 for i in range(3)],
                              draws=3,max_extra=3,capacity=81920,target=0.9))
    shutil.copyfile(src/'profile.json',out/'profile.json')
PY
sha256sum adaptive{,_worker}.py calibration/{jitter,step_cost}.py risk_run.py risk-worker.sh risk_model.py budget_predict.py run-adaptive.sh "$root"/seeds.json "$root"/*/{plan,profile}.json > "$root/inputs.sha256"
grep -q '^python3 -u risk_run.py ' risk-worker.sh
for seed in "$@";do
    sha256sum -c --quiet "$root/inputs.sha256"
    out="$root/$seed"
    pids=()
    for label in "$seed" "$((seed+101))" "$((seed+202))";do
        sed 's/^python3 -u risk_run\.py /python3 -u adaptive_worker.py /' risk-worker.sh |
            bash -s -- "$out" "$label" > "$out/$label.log" 2>&1 &
        pids+=("$!")
        sleep 4
    done
    rc=0
    for pid in "${pids[@]}";do wait "$pid" || rc=1;done
    if [[ $rc != 0 ]];then exit 1;fi
    sha256sum -c --quiet "$root/inputs.sha256"
    echo "$seed finished"
done
