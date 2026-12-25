#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
 new)
  root="$(mktemp -d "$PWD/runs/visibility-XXXXXX")"
  echo "$root"
  python3 -u visibility_setup.py "$root" "$(cat calibration/complex.txt)"
  python3 -u complex_trial.py "$root/dev" sim
  python3 -u visibility_freeze.py "$root"
  bash run-visibility.sh blind "$root"
  ;;
 cpu|blind)
  root="$(realpath "${2:?folder}")"
  exec 9>"$root/pipeline.lock"
  flock -n 9
  export CUDA_VISIBLE_DEVICES=""
  python3 -c 'from visibility_predict import *; frozen(Path(sys.argv[1]))' "$root"
  for tag in fork join; do
    if [[ ! -f "$root/$tag/precommit.json" ]]; then
      [[ ! -e "$root/fork/gpu" && ! -e "$root/join/gpu" ]]
      python3 -u complex_trial.py "$root/$tag" sim
      python3 -u visibility_predict.py "$root" "$tag"
    fi
  done
  python3 -c 'from visibility_predict import *;verify_predictions(Path(sys.argv[1]))' "$root"
  echo "all predictions sealed $(date -Iseconds)"
  if [[ "$1" == cpu ]]; then exit; fi
  unset CUDA_VISIBLE_DEVICES
  for tag in fork join; do
    python3 -u complex_trial.py "$root/$tag" gpu
  done
  python3 -u visibility_score.py "$root"
  ;;
 *) echo "Usage: bash run-visibility.sh new | cpu DIR | blind DIR";exit 2;;
esac
