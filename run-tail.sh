#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  cpu|new)
    mkdir -p runs
    folder="$(mktemp -d "$PWD/runs/tail-XXXXXX")"
    echo "$folder"
    python3 tail_trial.py "$folder"
    cp presets/4060/tail.json "$folder/model.json"
    python3 tail_predict.py "$folder" freeze
    ;;
  resume)
    folder="$(realpath "${2:?missing experiment directory}")"
    ;;
  *) echo 'Usage: bash run-tail.sh cpu | new | resume DIR';exit 2;;
esac
if [[ ! -f "$folder/forecast.seal" ]]; then
    [[ ! -d "$folder/gpu" ]]
    if [[ ! -f "$folder/sim.seal" ]]; then
        CUDA_VISIBLE_DEVICES="" python3 -u ordered_trial.py "$folder" sim
    fi
    CUDA_VISIBLE_DEVICES="" python3 -u tail_predict.py "$folder" predict
fi
if [[ "$1" == cpu ]]; then exit; fi
python3 -u ordered_trial.py "$folder" gpu
python3 -u tail_score.py "$folder"
