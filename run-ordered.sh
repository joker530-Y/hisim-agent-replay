#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  new|cpu)
    mkdir -p runs
    folder="$(mktemp -d "$PWD/runs/ordered-XXXXXX")"
    echo "$folder"
    cp presets/4060/ordered.json "$folder/calibration.json"
    python3 -u ordered_trial.py "$folder" setup sim
    python3 -u ordered_predict.py "$folder"
    if [[ "$1" == cpu ]]; then exit; fi
    ;;
  resume)
    folder="$(realpath "${2:?experiment directory}")"
    if [[ ! -f "$folder/forecast.seal" ]]; then
        [[ ! -d "$folder/gpu" ]]
        python3 -u ordered_trial.py "$folder" sim
        python3 -u ordered_predict.py "$folder"
    fi
    ;;
  *) echo "Usage: bash run-ordered.sh cpu | new | resume DIR"; exit 2;;
esac
python3 -u ordered_trial.py "$folder" gpu
python3 -u ordered_score.py "$folder"
