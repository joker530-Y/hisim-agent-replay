#!/usr/bin/env bash
# Simulator only, no GPU scoring or historical target hits. Input is a Weka
# window manifest with orders A and B as in the blind experiment.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == --check ]];then check_only=1;shift;else check_only=0;fi
case ${1:-} in
    3|5|12) budget=$1 ;;
    *) echo 'Usage: bash run-lite.sh [--check] {3|5|12} [manifest.json]' >&2;exit 2;;
esac
src="$PWD/runs/risk-TPTGWm"
sha256sum --check --quiet "$src/inputs.sha256"
out=$(mktemp -d "$PWD/runs/lite-$budget-XXXXXX")
echo "$out"
python3 - "$src" "$out" "$budget" "${2:-}" <<'PY'
from pathlib import Path
from fit4060 import load,save
from blind_trial import check
import sys,shutil
src,out=map(Path,sys.argv[1:3])
original=Path(load(src/'plan.json')['source'])
check(original)
settings=out/'inputs'
(settings/'81920').mkdir(parents=True)
for name in ('feedback.json','full-table.json','81920/settings.json'):
    shutil.copyfile(original/name,settings/name)
cfg=load(original/'config.json')
cfg['predictor']['database_path']=str(settings/'full-table.json')
save(settings/'config.json',cfg)
manifest=load(sys.argv[4] or original/'manifest.json')
if set(manifest['orders'])!={'A','B'} or not all(len(groups)==10 and all(len(group)==4 for group in groups) for groups in manifest['orders'].values()):
    raise ValueError('expected 2 orders of 10 four-way waves')
save(settings/'manifest.json',manifest)
from blind_trial import digest
files=['feedback.json','full-table.json','config.json','manifest.json','81920/settings.json']
save(settings/'freeze.json',dict(code=load(original/'freeze.json')['code'],files={f:digest(settings/f) for f in files}))
save(out/'plan.json',dict(source=str(settings),capacity=81920,workers=[404,505,606],draws=int(sys.argv[3]),target=.9))
shutil.copyfile(src/'profile.json',out/'profile.json')
check(settings)
PY
if ((check_only));then
    python3 - "$out" <<'PY'
import sys
from pathlib import Path
from budget_predict import specs_for,load
specs=specs_for(load(Path(sys.argv[1])/'plan.json'))
print(len(specs),'waves,',sum(len(x['specs']) for x in specs.values()),'requests per draw')
PY
    exit 0
fi
pids=()
for worker in 404 505 606;do
    bash risk-worker.sh "$out" "$worker" > "$out/$worker.log" 2>&1 &
    pids+=("$!")
    sleep 4
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1; done
if [[ $rc != 0 ]];then exit 1;fi
python3 budget_predict.py "$out"
echo "$out/simulation-only.json"
