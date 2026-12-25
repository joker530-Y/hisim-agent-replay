#!/usr/bin/env bash
# Fresh short-output periods with the same seed groups. No access to former GPU records.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# == 0 ]];then
    out=$(mktemp -d "$PWD/runs/bracket-XXXXXX")
    echo "$out" > calibration/bracket.txt
    echo "$out"
    python3 - "$out" <<'PY'
import sys,shutil
from pathlib import Path
from fit4060 import load,save
d=Path(sys.argv[1])
main=Path(Path("calibration/runtime.txt").read_text().strip())
schedule=[name for name in load(main/"protocol.json")["schedule"] if name.endswith("short")]
save(d/"protocol.json",{"schedule":schedule,"primary":"3 decode clock variants, edge-linked midpoint on matched hardware, no label feedback","controls":["bracket weighted median","prior simulated static clock"],"thresholds":[.8,.90,.90,.65]})
shutil.copyfile(main/"short.json",d/"short.json")
for name in schedule:
    (d/name).mkdir()
    for item in ("plan.json","profile.json"):
        shutil.copyfile(main/name/item,d/name/item)
PY
    sha256sum run-{runtime,bracket}.sh runtime_{client,probe,clock,export,bracket}.py prefix_{model,sensitivity,extract}.py risk-worker.sh serve-stress.sh stress.py calibration/{kv_probe,jitter,step_cost}.py "$out"/{short,protocol}.json "$out"/*/{plan,profile}.json > "$out/inputs.sha256"
else
    out=$(realpath "$1")
fi
sed 's@cp runtime_clock.py "@cp runtime_clock.py "$TRACE_OVERLAY/single_clock.py"; cp runtime_bracket.py "@' run-runtime.sh | bash -s -- "$out"

