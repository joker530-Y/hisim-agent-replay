#!/usr/bin/env bash
# WSL. Separate inference and evaluation. Pass experiment directory explicitly
# for verification and scoring so a later run cannot change the selected set.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    simulate)
        shift
        bash run-adaptive.sh "$@"
        root=$(cat calibration/adaptive.txt)
        ;;
    export|score)
        root=$(realpath "${2:?experiment directory required}")
        ;;
    *)
        echo 'Usage: bash adaptive-pipeline.sh simulate [first_seed ...] | export EXPERIMENT | score EXPERIMENT [BUDGET]' >&2
        exit 2
        ;;
esac
sha256sum --check --quiet "$root/inputs.sha256"
if [[ ${1:-} == score ]];then
    budget=${3:-"$PWD/runs/budget-pxy6J6"}
    sha256sum --check --quiet "$budget/inputs.sha256"
    for mode in history fresh;do
        python3 adaptive_study.py "$root" "$budget" "$mode"
    done
else
    python3 adaptive_export.py "$root"/[0-9]*
fi
