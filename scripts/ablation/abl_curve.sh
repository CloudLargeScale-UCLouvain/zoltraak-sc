#!/usr/bin/env bash
# Self-contained k-curve launcher: every (dataset x classifier) cell, k=1..12.
#
# Usage: bash scripts/ablation/abl_curve.sh
#
# This is the one-shot alternative to hand-launching abl_cell.sh streams in tmux.
# The tmux form (see README.md) is preferred day to day because each stream gets
# its own attachable session; this one is for unattended reruns.
#
# NEVER pass --workers with --agent mab -- Thompson sampling learns a posterior
# across samples, so splitting it creates independent half-trained copies.
# Concurrency here is across cells (separate processes), never within a cell.
set -u

cd "$(dirname "$0")/../.." || exit 1
export ZSC_RESULTS_DIR="${ZSC_RESULTS_DIR:-results-ablation}"

PY="${PY:-python3}"   # a python with the requirements and the native EVM
export CUDA_VISIBLE_DEVICES=""

ORDER=(LIVE_NOPS BYTE_MIMICRY ADD_REWRITE OPCODE_MIMICRY \
       PUSH_POP_PADDING FAKE_BRANCH JUMPDEST_SCATTER PUSH_EXTEND \
       JUMP_SPLIT SENSITIVE_DILUTION SELECTOR_SPLIT SENSITIVE_GUARD)

MAP="${MAP:-results-summaries/ablation/curve_map.txt}"
FAIL="${FAIL:-$ZSC_RESULTS_DIR/curve_fail.txt}"
LOGS="${LOGS:-$ZSC_RESULTS_DIR/curve_logs}"
SEED="${SEED:-42}"
MAXSTEPS="${MAXSTEPS:-30}"
# Each single-worker MAB stream uses about one core. OMP/MKL threads are pinned
# to 1 at import in run_attack_parallel.py, so these do not oversubscribe.
MAXJ="${MAXJ:-12}"
DATASETS="${DATASETS:-phishing1_PhishingHook phishing2_sizematched rug_pull ponzi honeypots_matched}"
mkdir -p "$LOGS"; touch "$MAP"

run_cell() {
  local ds=$1 clf=$2 k tf b a d
  for k in $(seq 1 12); do
    if grep -q " $ds $clf k=$k " "$MAP" 2>/dev/null; then continue; fi
    tf=$(IFS=,; echo "${ORDER[*]:0:$k}")
    # Run directory from the run's own stdout -- see abl_cell.sh for why a
    # count-based guard is unsafe once anything else writes to the same cell.
    "$PY" scripts/run_attack_parallel.py \
      --dataset "$ds" --classifier "$clf" --agent mab \
      --max-steps "$MAXSTEPS" --seed "$SEED" --transforms "$tf" --no-progress \
      >> "$LOGS/${ds}_${clf}.log" 2>&1
    d=$(grep -aoE "Results saved to .+/" "$LOGS/${ds}_${clf}.log" | tail -1 \
        | sed -E 's|^Results saved to ||; s|/+$||')
    d=${d#"$PWD/"}   # runner prints an absolute path; keep the map repo-relative
    if [ -n "$d" ] && [ -d "$d" ] && ! grep -q "^$d " "$MAP" 2>/dev/null; then
      echo "$d $ds $clf k=$k mab $tf" >> "$MAP"
      echo "[$(date +%H:%M)] done $ds/$clf k=$k"
    else
      echo "FAILED $ds $clf k=$k" >> "$FAIL"
      echo "[$(date +%H:%M)] FAILED $ds/$clf k=$k"
    fi
  done
  echo "[$(date +%H:%M)] === CELL COMPLETE: $ds/$clf ==="
}

# Longest-processing-time-first: slowest-under-MAB classifier first, so no slow
# cell becomes the tail. (forta grinds under MAB; opcode converges in ~1 step.)
CELLS=()
for ds in $DATASETS; do
  for clf in forta_ngram gcn_cfg gat_cfg cnn_bytecode eca_efficientnet opcode_histogram; do
    CELLS+=("$ds $clf")
  done
done

for cell in "${CELLS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 20; done
  run_cell $cell &
done
wait
echo "ALL DONE: $(wc -l < "$MAP") map lines"
