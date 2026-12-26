#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  cpu|new)
    mkdir -p runs
    folder="$(mktemp -d "$PWD/runs/joint-XXXXXX")"
    echo "$folder"
    python3 joint_trial.py "$folder"
    cp presets/4060/joint.json "$folder/model.json"
    python3 joint_predict.py "$folder" freeze
    ;;
  resume|cpu-resume)
    folder="$(realpath "${2:?missing experiment directory}")"
    ;;
  *) echo 'Usage: bash run-joint.sh cpu | cpu-resume DIR | new | resume DIR';exit 2;;
esac
if [[ "$1" == cpu* ]]; then
    CUDA_VISIBLE_DEVICES="" python3 -u joint_predict.py "$folder" cpu
    exit
fi
if [[ ! -f "$folder/budget.seal" && ! -d "$folder/gpu" ]]; then
    python3 joint_budget.py "$folder" register
fi
if [[ ! -f "$folder/forecast.seal" ]]; then
    [[ ! -d "$folder/gpu" ]]
    if [[ ! -f "$folder/sim.seal" ]]; then
        CUDA_VISIBLE_DEVICES="" python3 -u ordered_trial.py "$folder" sim
    fi
    CUDA_VISIBLE_DEVICES="" python3 -u joint_predict.py "$folder" predict
fi
if [[ ! -f "$folder/gpu.seal" ]]; then
    python3 -u ordered_trial.py "$folder" gpu
fi
python3 -u joint_score.py "$folder"
if [[ -f "$folder/budget.seal" ]]; then
    python3 joint_budget.py "$folder" score
fi
python3 joint_diagnose.py "$folder"
