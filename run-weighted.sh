#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
budget="$PWD/runs/budget-pxy6J6"
sha256sum -c --quiet "$budget/inputs.sha256"
if [[ $# == 0 ]];then
    root=$(mktemp -d "$PWD/runs/weighted-XXXXXX")
    echo "$root"
    echo "$root" > calibration/weighted.txt
    python3 weighted_lock.py "$root" "$budget"
    sha256sum "$root"/freeze.json > "$root/inputs.sha256"
else
    root=$(realpath "$1")
fi
check_lock(){
    sha256sum -c --quiet "$root/inputs.sha256"
    python3 -c 'from blind_trial import check,Path,sys;check(Path(sys.argv[1]))' "$root"
    test "$(git -C "${HISIM_HOME:-$HOME/modelscope_2027}/sglang" rev-parse HEAD)" = "$(cat "$root/commit.txt")"
}
check_lock
grep -q '^python3 -u risk_run.py ' risk-worker.sh
run_sim(){
    for seed in $(python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["seeds"])' "$root/plan.json");do
        check_lock
        out="$root/$seed"
        if [[ -f "$out/success" ]];then continue;fi
        echo "start $seed $(date -Is)"
        pids=()
        for label in "$seed" "$((seed+1))" "$((seed+2))";do
            sed 's/^python3 -u risk_run\.py /python3 -u weighted_worker.py /' risk-worker.sh |
                bash -s -- "$out" "$label" > "$out/$label.log" 2>&1 &
            pids+=("$!")
            sleep 4
        done
        rc=0
        for pid in "${pids[@]}";do wait "$pid" || rc=1;done
        if [[ $rc != 0 ]];then return 1;fi
        check_lock
        touch "$out/success"
        echo "completed $seed $(date -Is)"
    done
}
run_gpu(){
    if [[ -f "$root/gpu-success" ]];then return;fi
    sleep 100
    check_lock
    bash risk-worker.sh "$root" gpu > "$root/gpu.log" 2>&1
    touch "$root/gpu-success"
    echo "hardware capture complete $(date -Is)"
}
run_gpu &
gpu_pid=$!
run_sim &
sim_pid=$!
rc=0
wait "$sim_pid" || rc=1
wait "$gpu_pid" || rc=1
check_lock
exit "$rc"
