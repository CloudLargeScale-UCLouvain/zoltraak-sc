#!/usr/bin/env bash
# GA-soft grid with chromosome length T (--max-steps T; query budget unchanged at 500), seed 42.
# Same command as the main grid otherwise. Runs the given cells one after another, each with W workers.
# Output: results-ga-length/t$T/<ds>/<clf>/run_*_ga_soft; logs in results-ga-length/logs-t$T/.
# Usage: T=5 scripts/ga_length/run_grid.sh <workers> "<ds> <clf>" ...
# Env:   PY (default python3), T (default 5)
set -uo pipefail
T=${T:-5}; PY=${PY:-python3}
W=$1; shift
cd "$(dirname "$0")/../.."
export ZSC_RESULTS_DIR=results-ga-length/t$T
export CUDA_VISIBLE_DEVICES=""   # CPU only, as for the paper
LOG=results-ga-length/logs-t$T
mkdir -p "$LOG"
for cell in "$@"; do
    set -- $cell; DS=$1; CLF=$2
    if ls -d "$ZSC_RESULTS_DIR/$DS/$CLF"/run_*_ga_soft/summary.json >/dev/null 2>&1; then
        echo "[$(date +%F_%T)] skip $DS $CLF (summary exists)"; continue
    fi
    echo "[$(date +%F_%T)] start $DS $CLF"
    "$PY" scripts/run_attack_parallel.py --dataset "$DS" --classifier "$CLF" --agent ga \
        --max-steps "$T" --seed 42 --workers "$W" --no-progress > "$LOG/${DS}_${CLF}.log" 2>&1
    rc=$?
    echo "[$(date +%F_%T)] end $DS $CLF exit=$rc"
done
echo "[$(date +%F_%T)] ALL DONE"
