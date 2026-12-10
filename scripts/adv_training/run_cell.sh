#!/usr/bin/env bash
# One adversarial-training cell: (dataset, classifier, generation agent).
# Settings: max-steps 30, proportion 0.2, seed 42; the C0 side of the re-attack is
# taken from the main grid (scripts/extract_c0_asr.py) instead of being re-run.
# The MAB re-attack runs with 1 worker in the background, next to random and GA.
# Outputs under results-adv-training/:
#   generated/<ds>/<clf>/                adversarial training samples (step 1)
#   models/<ds>/<clf>_cadv_<gen>/        C_adv (step 2)
#   adv-training/<ds>/<clf>/cadv_<gen>/  clean accuracy, reclassify, re-attack (steps 3-5)
# Step 4 re-classifies the evasive outputs of the main grid in results/<ds>/<clf>/
# (the 12 runs of seeds 42-44), so the main grid must be complete first.
#
# Usage: scripts/adv_training/run_cell.sh <dataset> <classifier> <random|ga> <workers>
# Env:   PY (default python3); PROP (default 0.2); N (re-attack sample cap, for a smoke test)
set -euo pipefail
DS=$1; CLF=$2; GEN=$3; W=$4
PY=${PY:-python3}; PROP=${PROP:-0.2}
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=""

is_proof() { grep -q '"jump_fixup": "proof"' "$1" || { echo "ERROR: $1 was not produced with the proof-checked jump fixup"; exit 1; }; }

ADV=results-adv-training/generated/$DS/$CLF
CADV=results-adv-training/models/$DS/${CLF}_cadv_$GEN
OUT=results-adv-training/adv-training/$DS/$CLF/cadv_$GEN
MAIN=results/$DS/$CLF
NARG=(); [[ -n "${N:-}" ]] && NARG=(--n "$N")
mkdir -p "$OUT"
ts() { date +%F_%T; }

echo "[$(ts)] start $DS $CLF gen=$GEN workers=$W"

if [[ ! -f $ADV/evasive_$GEN.txt ]]; then
    echo "[$(ts)] step 1 generate"
    "$PY" scripts/adv_generate.py --dataset "$DS" --classifier "$CLF" --agent "$GEN" \
        --proportion "$PROP" --max-steps 30 --workers "$W" --output-dir "$ADV"
fi
is_proof "$ADV/generation_$GEN.json"

if [[ ! -f $CADV/test_correct_malicious.txt ]]; then
    echo "[$(ts)] step 2 retrain"
    OMP_NUM_THREADS=$W MKL_NUM_THREADS=$W "$PY" scripts/adv_retrain.py --dataset "$DS" \
        --classifier "$CLF" --adv-dir "$ADV" --agent "$GEN" --output-dir "$CADV" --device cpu
fi

if [[ ! -f $OUT/clean_accuracy.json ]]; then
    echo "[$(ts)] step 3 clean accuracy"
    "$PY" scripts/adv_evaluate_parallel.py --dataset "$DS" --classifier "$CLF" \
        --cadv-dir "$CADV" --mode clean --output "$OUT/clean_accuracy.json"
fi

if [[ ! -f $OUT/reclassify.json ]]; then
    echo "[$(ts)] step 4 reclassify"
    "$PY" scripts/adv_reclassify.py --dataset "$DS" --classifier "$CLF" \
        --cadv-dir "$CADV" --run-dir "$MAIN" --output "$OUT/reclassify.json"
fi

reattack() {  # <agent> <workers>
    if [[ -f $OUT/reattack_$1.json ]]; then is_proof "$OUT/reattack_$1.json"; return 0; fi
    echo "[$(ts)] step 5 re-attack $1"
    "$PY" scripts/adv_evaluate_parallel.py --dataset "$DS" --classifier "$CLF" \
        --cadv-dir "$CADV" --mode attack --agent "$1" --max-steps 30 --workers "$2" \
        --skip-c0 "${NARG[@]+"${NARG[@]}"}" --output "$OUT/reattack_$1.json"
    is_proof "$OUT/reattack_$1.json"
    echo "[$(ts)] re-attack $1 done"
}

reattack mab 1 > "$OUT/reattack_mab.log" 2>&1 &
MAB_PID=$!
reattack random "$W"
reattack ga "$W"
wait "$MAB_PID"
echo "[$(ts)] DONE $DS $CLF gen=$GEN"
