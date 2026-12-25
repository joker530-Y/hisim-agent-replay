#!/usr/bin/env bash
# Copy only frozen inputs. A repeat of known trajectories is not a new blind test.
set -euo pipefail
cd "$(dirname "$0")"
source_run=$(realpath "${1:-$(cat calibration/robust.txt)}")
sha256sum -c --quiet "$source_run"/{inputs,analysis,probability}.sha256
out=$(mktemp -d "$PWD/runs/repeat72-XXXXXX")
echo "$out"
cp "$source_run"/{schedule,protocol.json,commit.txt,probability.sha256,feedback.json,full-table.json,config.json,frozen-probability.tar.gz,analysis.sha256} "$out/"
for group in "$source_run"/r{1,2,3}-{mixed,long};do
    dest="$out/$(basename "$group")"
    mkdir "$dest"
    cp "$group/manifest.json" "$dest/"
done
python3 - "$source_run" "$out" <<'PY'
from pathlib import Path
import sys
from blind_trial import digest
from fit4060 import load,save
src,out=map(Path,sys.argv[1:])
cfg=load(out/'config.json')
cfg['predictor']['database_path']=str(out/'full-table.json')
save(out/'config.json',cfg)
lines=[]
for line in (src/'inputs.sha256').read_text().splitlines():
    _,name=line.split(maxsplit=1)
    p=Path(name)
    if p.is_relative_to(src):
        p=out/p.relative_to(src)
    lines.append(f'{digest(p)}  {p}\n')
(out/'inputs.sha256').write_text(''.join(lines))
PY
sha256sum -c --quiet "$out"/{inputs,analysis}.sha256
if [[ ${2:-} == --prepare-only ]];then exit 0;fi
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
bash run-robust.sh "$out"
python3 robust_audit.py "$out"
