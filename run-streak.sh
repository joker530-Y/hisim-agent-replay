#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  cpu|four|new)
    mkdir -p runs
    folder="$(mktemp -d "$PWD/runs/streak-XXXXXX")"
    echo "$folder"
    python3 streak_trial.py "$folder"
    cp presets/4060/streak.json "$folder/model.json"
    python3 streak_predict.py "$folder" freeze
    ;;
  resume|cpu-resume|four-resume)
    folder="$(realpath "${2:?missing experiment directory}")"
    ;;
  *) echo 'Usage: bash run-streak.sh cpu | cpu-resume DIR | four | four-resume DIR | new | resume DIR';exit 2;;
esac
if [[ "$1" == four* ]]; then
    CUDA_VISIBLE_DEVICES="" python3 -u streak_four.py "$folder" cpu
    exit
fi
if [[ "$1" == cpu* ]]; then
    CUDA_VISIBLE_DEVICES="" python3 -u streak_predict.py "$folder" cpu
    exit
fi
if [[ ! -f "$folder/forecast.seal" ]]; then
    [[ ! -d "$folder/gpu" ]]
    if [[ ! -f "$folder/sim.seal" ]]; then
        CUDA_VISIBLE_DEVICES="" python3 -u ordered_trial.py "$folder" sim
    fi
    CUDA_VISIBLE_DEVICES="" python3 -u streak_predict.py "$folder" predict
fi
if [[ ! -f "$folder/gpu.seal" ]]; then
    python3 -u ordered_trial.py "$folder" gpu
fi
python3 -u streak_score.py "$folder"
python3 -u streak_four.py "$folder" audit
