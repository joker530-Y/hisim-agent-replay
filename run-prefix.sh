#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (($#==0));then
    out=$(mktemp -d "$PWD/runs/prefix-XXXXXX")
    python3 prefix_plan.py "$out"
    echo "$out" > calibration/prefix.txt
    sha256sum run-prefix.sh prefix_plan.py risk_run.py risk-worker.sh calibration/{jitter,kv_probe,step_cost}.py "$out"/design.json "$out"/*/plan.json "$out"/3*/profile.json > "$out/inputs.sha256"
else
    out=$(realpath "$1")
fi
sha256sum -c --quiet "$out/inputs.sha256"
test "$(git -C "${HISIM_HOME:-$HOME/modelscope_2027}/sglang" rev-parse HEAD)" = "$(cat "$(cat calibration/blind.txt)"/commit.txt)"
hardware(){
    sleep 100
    for k in short long;do
        d="$out/$k"
        if [[ -f "$d/hardware.sha256" ]];then continue;fi
        bash risk-worker.sh "$d" gpu > "$d/gpu.log" 2>&1
        sha256sum "$d"/gpu/{done.json,trace.events,settings.json} "$d"/gpu/[AB]?/*.json > "$d/hardware.sha256"
        echo "hardware $k complete $(date -Is)"
    done
}
simulate(){
    for i in $(python3 -c 'import json,sys;print(*json.load(open(sys.argv[1]))["new_seeds"])' "$out/design.json");do
        d="$out/$i"
        if [[ -f "$d/success" ]];then continue;fi
        echo "start $i $(date -Is)"
        pids=()
        for s in "$i" "$((i+1))" "$((i+2))"; do
            bash risk-worker.sh "$d" "$s" > "$d/$s.log" 2>&1 &
            pids+=("$!")
            sleep 4
        done
        rc=0
        for pid in "${pids[@]}";do wait "$pid" || rc=1;done
        if [[ $rc != 0 ]];then return 1;fi
        touch "$d/success"
        echo "sim $i complete $(date -Is)"
    done
}
hardware &
gpu=$!
simulate &
sim=$!
rc=0
wait "$sim" || rc=1
wait "$gpu" || rc=1
sha256sum -c --quiet "$out/inputs.sha256"
exit "$rc"
