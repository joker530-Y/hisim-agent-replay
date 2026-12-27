#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    cpu|new)
        mkdir -p runs
        root="$(mktemp -d "$PWD/runs/prop-XXXXXX")"
        echo "$root"
        python3 prop_trial.py "$root" setup
        cp presets/4060/prop.json "$root/model.json"
        python3 prop_predict.py "$root" freeze
        ;;
    resume|cpu-resume) root="$(realpath "${2:?missing experiment directory}")" ;;
    *) echo 'Usage: bash run-prop.sh cpu | new | resume DIR | cpu-resume DIR';exit 2;;
esac
if [[ "$1" == cpu* ]]; then
    CUDA_VISIBLE_DEVICES="" python3 -u prop_trial.py "$root" four
    CUDA_VISIBLE_DEVICES="" python3 -u prop_predict.py "$root" cpu
    exit
fi
if [[ ! -f "$root/forecast.seal" ]]; then
    [[ ! -d "$root/gpu" ]]
    if [[ ! -f "$root/sim.seal" ]]; then
        CUDA_VISIBLE_DEVICES="" python3 -u prop_trial.py "$root" sim
    fi
    CUDA_VISIBLE_DEVICES="" python3 -u prop_predict.py "$root" predict
fi
if [[ ! -f "$root/gpu.seal" ]]; then
    python3 -u ordered_trial.py "$root" gpu
fi
python3 -u prop_score.py "$root"
