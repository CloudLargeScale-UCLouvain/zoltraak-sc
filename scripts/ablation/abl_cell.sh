#!/usr/bin/env bash
# k-curve driver: MAB nested-prefix, k=1..12 per cell, sequential within a stream.
#
# Usage: bash scripts/ablation/abl_cell.sh <dataset> <classifier> [<dataset> <classifier> ...]
#
# Runs one stream of cells back to back. Parallelism comes from launching several
# of these in separate tmux sessions (see README.md) -- NOT from --workers, which
# must never be passed with --agent mab.
#
# Resumable: a (dataset, classifier, k) already present in $MAP is skipped, so a
# killed stream can simply be relaunched with the same arguments.
set -u

cd "$(dirname "$0")/../.." || exit 1
export ZSC_RESULTS_DIR="${ZSC_RESULTS_DIR:-results-ablation}"

PY="${PY:-python3}"   # a python with the requirements and the native EVM

# CPU-only, to match the main grid (whose cnn/eca also run on CPU) and to avoid
# GPU-memory contention. Do not remove.
export CUDA_VISIBLE_DEVICES=""

ORDER=(LIVE_NOPS BYTE_MIMICRY ADD_REWRITE OPCODE_MIMICRY \
       PUSH_POP_PADDING FAKE_BRANCH JUMPDEST_SCATTER PUSH_EXTEND \
       JUMP_SPLIT SENSITIVE_DILUTION SELECTOR_SPLIT SENSITIVE_GUARD)

MAP="${MAP:-results-summaries/ablation/curve_map.txt}"
FAIL="${FAIL:-$ZSC_RESULTS_DIR/curve_fail.txt}"
mkdir -p "$ZSC_RESULTS_DIR"
SEED="${SEED:-42}"
MAXSTEPS="${MAXSTEPS:-30}"
mkdir -p "$(dirname "$MAP")"; touch "$MAP"

# Print the EVM backend so a run with an unexpected setup is visible.
echo "python : $PY"
echo "backend: $("$PY" -c 'from evm.mini_evm import evm_backend; print(evm_backend())' 2>&1 | tail -1)"
echo "seed   : $SEED   max-steps: $MAXSTEPS"
echo "map    : $MAP"

while [ $# -ge 2 ]; do
  ds=$1; clf=$2; shift 2
  echo "================================================================"
  echo " CELL  $ds / $clf   started $(date +%H:%M:%S)"
  echo "================================================================"
  for k in $(seq 1 12); do
    if grep -q " $ds $clf k=$k " "$MAP" 2>/dev/null; then
      echo "  k=$k  already in map, skip"; continue
    fi
    tf=$(IFS=,; echo "${ORDER[*]:0:$k}")
    echo ""
    echo "  ---- k=$k  $(date +%H:%M:%S)  [$tf]"
    # Take the run directory from the run's OWN stdout ("Results saved to .../").
    # Do not infer it by diffing the directory listing: make_run_dir numbers by
    # len(existing) per (dataset, classifier), so any other stream writing to the
    # same cell concurrently would make a count- or newest-based guess re-label
    # somebody else's run. Parsing stdout is exact and concurrency-safe.
    # A crashed run prints nothing and creates nothing, so $d stays empty.
    cap=$(mktemp)
    "$PY" scripts/run_attack_parallel.py \
      --dataset "$ds" --classifier "$clf" --agent mab \
      --max-steps "$MAXSTEPS" --seed "$SEED" --transforms "$tf" 2>&1 | tee "$cap"
    d=$(grep -aoE "Results saved to .+/" "$cap" | tail -1 \
        | sed -E 's|^Results saved to ||; s|/+$||')
    d=${d#"$PWD/"}   # runner prints an absolute path; keep the map repo-relative
    rm -f "$cap"
    if [ -n "$d" ] && [ -d "$d" ]; then
      echo "$d $ds $clf k=$k mab $tf" >> "$MAP"
      echo "  k=$k OK -> $d   (map: $(wc -l < "$MAP"))"
    else
      echo "FAILED $ds $clf k=$k" >> "$FAIL"
      echo "  k=$k *** FAILED ***"
    fi
  done
  echo " CELL COMPLETE  $ds / $clf   $(date +%H:%M:%S)"
done
echo ""
echo "STREAM DONE.  map = $(wc -l < "$MAP") lines"
