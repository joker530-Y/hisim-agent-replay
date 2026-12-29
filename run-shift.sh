#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    cpu|new)
        mkdir -p runs
        root="$(mktemp -d "$PWD/runs/shift-XXXXXX")"
        echo "$root"
        python3 shift_trial.py "$root" setup
        cp presets/4060/shift.json "$root/model.json"
        python3 shift_predict.py "$root" freeze
        ;;
    resume|cpu-resume) root="$(realpath "${2:?missing experiment directory}")" ;;
    *) echo 'Usage: bash run-shift.sh cpu | new | resume DIR | cpu-resume DIR';exit 2;;
esac
capture() {
    local log attempt
    for attempt in 1 2 3; do
        log="$(mktemp "$root/attempt-XXXXXX")"
        if "$@" 2>&1 | tee "$log" | tee -a "$root/run.log"; then
            return 0
        fi
        grep -Fq 'OSError: [Errno 61] No data available' "$log" || return 1
        grep -Fq 'server is fired up and ready' "$log" || return 1
        sleep 5
    done
    return 1
}
if [[ "$1" == cpu* ]]; then
    capture env CUDA_VISIBLE_DEVICES="" python3 -u shift_trial.py "$root" four
    CUDA_VISIBLE_DEVICES="" python3 -u shift_predict.py "$root" cpu
    exit
fi
if [[ ! -f "$root/forecast.seal" ]]; then
    [[ ! -d "$root/gpu" ]]
    if [[ ! -f "$root/sim.seal" ]]; then
        capture env CUDA_VISIBLE_DEVICES="" python3 -u shift_trial.py "$root" sim
    fi
    CUDA_VISIBLE_DEVICES="" python3 -u shift_predict.py "$root" predict
fi
if [[ ! -f "$root/gpu.seal" ]]; then
    capture python3 -u ordered_trial.py "$root" gpu
fi
python3 -u shift_score.py "$root"
