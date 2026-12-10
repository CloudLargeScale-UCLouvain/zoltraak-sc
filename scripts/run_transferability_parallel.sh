#!/usr/bin/env bash
#
# Run run_transferability.py as parallel (dataset, seed) slices, then merge.
#
# Why: run_transferability.py is single-threaded and calls predict() one bytecode
# at a time -- ~210k classifications end to end. Splitting into 15 independent
# (dataset, seed) slices uses the box properly.
#
# Why CPU and not GPU:
#   - predict() is batch-1. The CNN wrapper documents that a batch-1 GPU forward
#     is dominated by kernel-launch overhead; the batched path (predict_batch) is
#     never called from here.
#   - For gcn/gat the cost is CFG construction, which is CPU-bound either way.
#   - Every RQ1 cell ran with CUDA_VISIBLE_DEVICES="". The transferability matrix
#     diagonal (source == target) should reproduce RQ1's evasion rates exactly;
#     GPU/CPU float differences can flip samples near the 0.5 threshold and would
#     turn that free correctness check into noise.
#
# Slice granularity is (dataset, seed), NOT (dataset, agent, seed): each process
# loads 6 target classifiers, so finer slicing multiplies model memory for no gain.
#
# Aggregation: each slice writes only its per-seed rows. The mean/std over seeds
# MUST be computed after merging -- a per-slice --out-agg would average one seed.
# We re-use the script's own aggregate() so the result matches a serial run.
#
# Usage (on condor):
#   bash scripts/run_transferability_parallel.sh [results-root] [max-parallel]
set -uo pipefail
cd "$(dirname "$0")/.."

ROOT="${1:-results-all}"
JOBS="${2:-15}"
OUT=results-summaries
TMP=/tmp/tf_slices
mkdir -p "$TMP" "$OUT"

export CUDA_VISIBLE_DEVICES=""

# CRITICAL: pin each slice to a single BLAS/torch thread.
# torch defaults to one thread per core, so N concurrent slices spawn N*ncores
# threads -- measured at 95 threads x 15 slices = ~1425 on a 32-core box. The
# result is pure context-switch thrash: a CNN forward that should take tens of
# milliseconds measured 1.58 s/sample, ~40x slower than a sklearn target on the
# same data. run_attack_parallel.py sets this per worker for the same reason.
# With 1 thread per slice, 15 slices sit comfortably inside 32 cores.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1

DATASETS=(phishing1_PhishingHook rug_pull phishing2_sizematched ponzi honeypots_matched)
SEEDS=(42 43 44)

echo "[$(date +%H:%M)] launching slices (root=$ROOT, max $JOBS parallel, CPU-only)"
for ds in "${DATASETS[@]}"; do
  for s in "${SEEDS[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
    (
      python scripts/run_transferability.py \
        --results-root "$ROOT" \
        --datasets "$ds" --seeds "$s" \
        --out-per-seed "$TMP/${ds}_${s}_seed.csv" \
        --out-agg      "$TMP/${ds}_${s}_agg.csv" \
        > "$TMP/${ds}_${s}.log" 2>&1
      echo "  [$(date +%H:%M)] done $ds seed=$s (exit $?)"
    ) &
  done
done
wait
echo "[$(date +%H:%M)] all slices finished"

fail=0
for f in "$TMP"/*.log; do grep -qiE "Traceback|Error" "$f" && { echo "  !! errors in $f"; fail=1; }; done
[ "$fail" = 1 ] && echo "  (inspect the logs above before trusting the merge)"

python3 - "$TMP" "$OUT" <<'PY'
import csv, sys, glob, os
sys.path.insert(0, "scripts")
from run_transferability import aggregate          # identical logic to a serial run

tmp, out = sys.argv[1], sys.argv[2]
rows = []
for p in sorted(glob.glob(os.path.join(tmp, "*_seed.csv"))):
    with open(p) as f:
        for r in csv.DictReader(f):
            r["transfer_rate"]     = float(r["transfer_rate"])
            r["n_source_evasive"]  = int(r["n_source_evasive"])
            r["n_target_evaded"]   = int(r["n_target_evaded"])
            r["seed"]              = int(r["seed"])
            rows.append(r)

per_seed_fields = ["dataset","agent","seed","source","target",
                   "n_source_evasive","n_target_evaded","transfer_rate","elapsed_seconds"]
agg_fields = ["dataset","agent","source","target","n_seeds",
              "rate_mean","rate_std","rate_min","rate_max",
              "n_source_mean","n_source_min","n_source_max"]

rows.sort(key=lambda r: (r["dataset"], r["agent"], r["seed"], r["source"], r["target"]))
for path, data, fields in ((f"{out}/transferability_per_seed.csv", rows, per_seed_fields),
                           (f"{out}/transferability_agg.csv", aggregate(rows), agg_fields)):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(data)
    print(f"  wrote {path} ({len(data)} rows)")

# Every (dataset, agent, source, target) must have all 3 seeds, or a slice died.
short = [r for r in aggregate(rows) if r["n_seeds"] != 3]
print(f"  cells with != 3 seeds: {len(short)}")
for r in short[:10]:
    print("    ", r["dataset"], r["agent"], r["source"], "->", r["target"], "n_seeds=", r["n_seeds"])
PY
echo "[$(date +%H:%M)] merge complete"
