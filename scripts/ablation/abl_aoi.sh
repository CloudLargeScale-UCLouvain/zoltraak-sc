#!/usr/bin/env bash
# single-transform / leave-one-out driver: per-transform efficacy and marginal contribution.
#
# Usage: bash scripts/ablation/abl_aoi.sh <dataset> <classifier> [<dataset> <classifier> ...]
#
# Per cell: 12 transforms x {single, loo} = 24 runs.
#   single = that transform ALONE      -> efficacy
#   loo = the other 11, it removed  -> marginal contribution
#
# --agent random, deliberately. Random does not adapt, so single-transform ASR is
# pure efficacy, uncontaminated by how fast Thompson sampling finds the arm. Use
# abl_cell.sh (MAB) for the k-curve; use this for per-transform attribution.
#
# Resumable: a (dataset, classifier, mode, transform) already in $MAP is skipped.
set -u

cd "$(dirname "$0")/../.." || exit 1
export ZSC_RESULTS_DIR="${ZSC_RESULTS_DIR:-results-ablation}"

PY="${PY:-python3}"   # a python with the requirements and the native EVM
export CUDA_VISIBLE_DEVICES=""

ALL=(LIVE_NOPS BYTE_MIMICRY ADD_REWRITE OPCODE_MIMICRY \
     PUSH_POP_PADDING FAKE_BRANCH JUMPDEST_SCATTER PUSH_EXTEND \
     JUMP_SPLIT SENSITIVE_DILUTION SELECTOR_SPLIT SENSITIVE_GUARD)

MAP="${MAP:-results-summaries/ablation/single_map.txt}"
FAIL="${FAIL:-$ZSC_RESULTS_DIR/single_fail.txt}"
mkdir -p "$ZSC_RESULTS_DIR"
SEED="${SEED:-42}"
MAXSTEPS="${MAXSTEPS:-30}"
WORKERS="${WORKERS:-1}"
# Which passes to run, in order. Override to e.g. MODES=single for efficacy only.
MODES="${MODES:-single loo}"
mkdir -p "$(dirname "$MAP")"; touch "$MAP"

echo "python : $PY"
echo "backend: $("$PY" -c 'from evm.mini_evm import evm_backend; print(evm_backend())' 2>&1 | tail -1)"
echo "seed   : $SEED   max-steps: $MAXSTEPS   workers: $WORKERS"
echo "map    : $MAP"

run_one() {  # $1=ds $2=clf $3=mode $4=transform $5=transform-list
  local ds=$1 clf=$2 mode=$3 tname=$4 tf=$5 b a d
  if grep -q " $ds $clf $mode $tname$" "$MAP" 2>/dev/null; then
    echo "  $mode $tname  already in map, skip"; return
  fi
  echo "  ---- $mode $tname  $(date +%H:%M:%S)"
  # Run directory comes from the run's OWN stdout -- see abl_cell.sh. This is
  # what makes it safe to run this sweep concurrently with the k-curve on the
  # same (dataset, classifier) cell; a count-based guard would mislabel runs.
  cap=$(mktemp)
  "$PY" scripts/run_attack_parallel.py \
    --dataset "$ds" --classifier "$clf" --agent random \
    --max-steps "$MAXSTEPS" --seed "$SEED" --workers "$WORKERS" \
    --transforms "$tf" 2>&1 | tee "$cap"
  d=$(grep -aoE "Results saved to .+/" "$cap" | tail -1 \
      | sed -E 's|^Results saved to ||; s|/+$||')
  d=${d#"$PWD/"}   # runner prints an absolute path; keep the map repo-relative
  rm -f "$cap"
  if [ -n "$d" ] && [ -d "$d" ]; then
    # Format: <dir> <dataset> <classifier> <mode> <transform>
    echo "$d $ds $clf $mode $tname" >> "$MAP"
    echo "  $mode $tname OK -> $d   (map: $(wc -l < "$MAP"))"
  else
    echo "FAILED $ds $clf $mode $tname" >> "$FAIL"
    echo "  $mode $tname *** FAILED ***"
  fi
}

while [ $# -ge 2 ]; do
  ds=$1; clf=$2; shift 2
  echo "================================================================"
  echo " CELL  $ds / $clf   started $(date +%H:%M:%S)"
  echo "================================================================"
  # Mode-major, not transform-major: finish every single-transform before starting any
  # leave-one-out. Single-transform ASR is the main measurement, while
  # LOO has signal on only some cells (the catalogue is redundant enough that
  # removing one transform usually costs ~1pp). If the sweep has to be cut short,
  # this ordering leaves a complete efficacy table rather than two half tables.
  for mode in $MODES; do
    for t in "${ALL[@]}"; do
      if [ "$mode" = single ]; then
        run_one "$ds" "$clf" single "$t" "$t"
      else
        rest=$(IFS=,; echo "${ALL[*]}"); rest=",${rest},"
        rest=${rest/,$t,/,}; rest=${rest#,}; rest=${rest%,}
        run_one "$ds" "$clf" loo "$t" "$rest"
      fi
    done
  done
  echo " CELL COMPLETE  $ds / $clf   $(date +%H:%M:%S)"
done
echo ""
echo "STREAM DONE.  map = $(wc -l < "$MAP") lines"
