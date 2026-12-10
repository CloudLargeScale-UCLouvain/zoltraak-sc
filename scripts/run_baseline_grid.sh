#!/usr/bin/env bash
# Evaluate the EVeilM baseline over a grid of (dataset x classifier) cells,
# with a hard cap on concurrency.
#
# Why the cap: each cell loads torch plus a model. Launching all 24 cells at
# once exhausts RAM and swap on a 15 GB box and freezes it. Six concurrent
# cells is known-good; the default here is 3, which leaves headroom.
#
# Resumable: a cell whose part-CSV already exists is skipped, so re-running
# after an interruption picks up where it stopped.
#
# Usage:
#   scripts/run_baseline_grid.sh                          # all datasets, repaired corpus
#   scripts/run_baseline_grid.sh honeypots_matched ponzi         # only these datasets
#   JOBS=4 scripts/run_baseline_grid.sh                   # raise concurrency
#   ROOT=data/baselines/eveilm scripts/run_baseline_grid.sh   # released corpus

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="${PY:-python3}"
if [ ! -x "$PY" ]; then
    echo "no python at $PY — set PY=/path/to/python" >&2
    exit 1
fi
ROOT="${ROOT:-data/baselines/eveilm_fixed}"
JOBS="${JOBS:-3}"
# TAG names the part-CSVs after the corpus, so a released-corpus run
# (ROOT=data/baselines/eveilm) lands on eveilm__* instead of masquerading as
# eveilm_fixed__*. Re-running resumes over existing part-CSVs.
TAG="${TAG:-$(basename "$ROOT")}"
if [ "$TAG" = "eveilm_fixed" ]; then
    OUT="${OUT:-results-baseline/parts_fixed}"
else
    OUT="${OUT:-results-baseline/parts}"
fi
JSON="${JSON:-results/baselines/$TAG}"
CLASSIFIERS="opcode_histogram forta_ngram cnn_bytecode eca_efficientnet gcn_cfg gat_cfg"

mkdir -p "$OUT" "$JSON" logs

if [ $# -gt 0 ]; then
    DATASETS="$*"
else
    DATASETS=$(find "$ROOT" -mindepth 1 -maxdepth 1 -type d \
               -exec test -f '{}/manifest.json' \; -print | xargs -n1 basename | sort)
fi

echo "corpus      : $ROOT"
echo "datasets    : $(echo $DATASETS | tr '\n' ' ')"
echo "concurrency : $JOBS"
echo "free mem    : $(free -g | awk '/^Mem:/{print $7}') GiB available, \
$(free -g | awk '/^Swap:/{print $4}') GiB swap free"
echo

# Build the job list, skipping cells already done.
JOBFILE=$(mktemp)
total=0; skipped=0
for ds in $DATASETS; do
    for clf in $CLASSIFIERS; do
        total=$((total+1))
        if [ -s "$OUT/${TAG}__${ds}__${clf}.csv" ]; then
            skipped=$((skipped+1)); continue
        fi
        echo "$ds $clf" >> "$JOBFILE"
    done
done
queued=$(wc -l < "$JOBFILE" 2>/dev/null || echo 0)
echo "cells: $total total, $skipped already done, $queued queued"
[ "$queued" -eq 0 ] && { echo "nothing to do"; rm -f "$JOBFILE"; exit 0; }

run_cell() {
    ds=$1; clf=$2
    log="logs/baseline_${TAG}_${ds}_${clf}.log"
    start=$(date +%s)
    PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      "$PY" scripts/run_baseline_eveilm.py \
        --dataset "$ds" --classifier "$clf" --baseline-root "$ROOT" \
        --csv "$OUT/${TAG}__${ds}__${clf}.csv" \
        --json-dir "$JSON" --save-per-sample > "$log" 2>&1
    rc=$?
    printf '[%s] %-22s %-18s %s (%ss)\n' "$(date +%H:%M:%S)" "$ds" "$clf" \
        "$([ $rc -eq 0 ] && echo OK || echo "FAILED rc=$rc — see $log")" \
        "$(( $(date +%s) - start ))"
}
export -f run_cell; export PY ROOT OUT JSON TAG

xargs -a "$JOBFILE" -P "$JOBS" -n 2 bash -c 'run_cell "$@"' _
rm -f "$JOBFILE"

echo
done_n=$(ls "$OUT"/${TAG}__*.csv 2>/dev/null | wc -l)
echo "part CSVs present: $done_n"
echo "merge with:"
echo "  awk 'FNR==1 && NR!=1 {next} {print}' $OUT/${TAG}__*.csv > results-summaries/baseline/baseline_${TAG}.csv"
