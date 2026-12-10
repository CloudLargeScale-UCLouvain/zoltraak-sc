#!/usr/bin/env bash
# Transferability of the GA-soft T=5 and T=10 evasive contracts (seed 42).
# CPU only, 1 thread per slice, one slice per (T, dataset), all slices in parallel.
# Input:  results-ga-length/t<T>/<ds>/<clf>/run_*_ga_soft/{summary.json,evasive_bytecodes.txt}
# Output: results-summaries/ga-length/slices/t<T>_<ds>_{seed,agg}.csv; logs in results-ga-length/logs-transfer/
# Usage:  scripts/ga_length/run_transferability.sh      Env: PY (default python3)
set -uo pipefail
PY=${PY:-python3}
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1
OUT=results-summaries/ga-length/slices; LOG=results-ga-length/logs-transfer
mkdir -p "$OUT" "$LOG"
for T in 5 10; do
    for ds in phishing1_PhishingHook rug_pull phishing2_sizematched ponzi honeypots_matched; do
        (
            "$PY" scripts/run_transferability.py --results-root "results-ga-length/t$T" \
                --datasets "$ds" --agents ga_soft --seeds 42 \
                --out-per-seed "$OUT/t${T}_${ds}_seed.csv" --out-agg "$OUT/t${T}_${ds}_agg.csv" \
                > "$LOG/t${T}_${ds}.log" 2>&1
            rc=$?
            echo "[$(date +%F_%T)] done t$T $ds exit=$rc"
        ) &
    done
done
wait
echo "[$(date +%F_%T)] ALL DONE"
