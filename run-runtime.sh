#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# == 0 ]];then
    out=$(mktemp -d "$PWD/runs/runtime-XXXXXX")
    python3 runtime_plan.py "$out"
    echo "$out" > calibration/runtime.txt
    sha256sum run-runtime.sh runtime_{client,plan,clock,probe}.py prefix_{model,extract}.py risk-worker.sh serve-stress.sh stress.py calibration/{kv_probe,jitter,step_cost}.py "$out"/{protocol,short,long}.json "$out"/*/{plan,profile}.json > "$out/inputs.sha256"
else
    out=$(realpath "$1")
fi
for name in $(python3 -c 'import sys,json;print(*json.load(open(sys.argv[1]))["schedule"])' "$out/protocol.json");do
    sha256sum -c --quiet "$out/inputs.sha256"
    d="$out/$name"
    if [[ -f "$d/success" ]];then continue;fi
    echo "start $name $(date -Is)"
    test "$(git -C "${HISIM_HOME:-$HOME/modelscope_2027}/sglang" rev-parse HEAD)" = "$(cat "$(cat calibration/blind.txt)"/commit.txt)"
    export RUNTIME_CALIBRATION="$(mktemp -d)/live.json"
    pids=()
    for s in gpu $(python3 -c 'import sys,json;print(*json.load(open(sys.argv[1]))["workers"])' "$d/plan.json");do
        sed -e 's/^python3 -u risk_run\.py /python3 -u runtime_client.py /' \
            -e 's/from jitter import activate/from runtime_clock import activate/' \
            -e '/cp calibration\/jitter.py/a\    cp runtime_clock.py "$TRACE_OVERLAY/runtime_clock.py"' \
            -e '/    backend=gpu/a\    export CACHE_EVENTS="$dir/combined.events"' risk-worker.sh |
            bash -s -- "$d" "$s" > "$d/$s.log" 2>&1 &
        pids+=("$!")
        sleep 6
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if [[ $rc != 0 ]];then exit 1;fi
    sha256sum -c --quiet "$out/inputs.sha256"
    sha256sum "$d"/gpu/{combined.events,done.json,slices.json,settings.json} "$d"/gpu/[AB]*/*.json > "$d/hardware.sha256"
    touch "$d/success"
    echo "completed $name $(date -Is)"
done
