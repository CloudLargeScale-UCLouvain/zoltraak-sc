#!/usr/bin/env bash
#
# Resume-aware attack driver.
#
# Same grid as attack-all.sh, but skips any (dataset, classifier, agent, seed)
# cell that already has a COMPLETED run, and prunes partial run dirs left behind
# by a killed run. Safe to re-invoke after an interruption — that is the point.
#
# "Completed" = a run dir whose summary.json exists AND whose `seed` matches.
# Run dir names don't encode the seed, so the seed is read from summary.json.
#
# Usage (identical to attack-all.sh):
#   bash scripts/attack-resume.sh 40 --seed 42
#   bash scripts/attack-resume.sh 40 --seed 42 --classifiers gcn_cfg eca_efficientnet
#   bash scripts/attack-resume.sh 40 --seed 42 --dry-run
#
set -euo pipefail
cd "$(dirname "$0")/.."
# CPU only, as for the paper: on a GPU some borderline predictions flip.
export CUDA_VISIBLE_DEVICES=""

cleanup() {
    echo ""
    echo "Caught signal — killing all children..."
    kill -TERM -$$ 2>/dev/null || true
    sleep 1
    kill -KILL -$$ 2>/dev/null || true
    exit 130
}
trap cleanup INT TERM

WORKERS="${1:?Usage: $0 <workers> [--dataset NAME] [--classifiers CLF...] [--seed N] [--dry-run]}"
shift
MAX_STEPS=30
SEED=42
DRY_RUN=0
NO_PRUNE=0
PRUNE_ONLY=0
AGENTS=()
ALL_AGENTS=(random mab ga ga_hard)

ALL_DATASETS=(phishing1_PhishingHook phishing2_sizematched rug_pull ponzi honeypots_matched)
ALL_CLASSIFIERS=(opcode_histogram forta_ngram cnn_bytecode eca_efficientnet gcn_cfg gat_cfg)

JUMP_FIXUP=1   # proof-checked jump fixup, on by default
DATASETS=()
CLASSIFIERS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASETS+=("$2"); shift 2 ;;
        --classifiers) shift; while [[ $# -gt 0 && "$1" != --* ]]; do CLASSIFIERS+=("$1"); shift; done ;;
        --seed) SEED="$2"; shift 2 ;;
        --agents) shift; while [[ $# -gt 0 && "$1" != --* ]]; do AGENTS+=("$1"); shift; done ;;
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --no-prune) NO_PRUNE=1; shift ;;
        --no-jump-fixup) JUMP_FIXUP=0; shift ;;
        --prune-only) PRUNE_ONLY=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

[[ ${#DATASETS[@]} -eq 0 ]] && DATASETS=("${ALL_DATASETS[@]}")
[[ ${#CLASSIFIERS[@]} -eq 0 ]] && CLASSIFIERS=("${ALL_CLASSIFIERS[@]}")
[[ ${#AGENTS[@]} -eq 0 ]] && AGENTS=("${ALL_AGENTS[@]}")

wants() { local a; for a in "${AGENTS[@]}"; do [[ "$a" == "$1" ]] && return 0; done; return 1; }

PY="${PY:-python}"

# Must mirror core/config.py::results_dir(). Without this, cell_done() and the
# pruner inspect results/ while the run writes to $ZSC_RESULTS_DIR -- every cell
# reads back as "already complete" and the campaign silently does nothing.
RESULTS_ROOT="${ZSC_RESULTS_DIR:-results}"

# --- prune partial run dirs (killed mid-run: no summary.json) ---------------
#
# SCOPED to this invocation's (dataset, classifier) cells ONLY. Pruning all of
# results/ would let a second concurrent stream on the same machine delete the
# first stream's in-flight run dir (it has no summary.json until it finishes).
# Two streams over disjoint datasets/classifiers are safe; a global prune is not.
#
# A partial dir carries no summary.json, so its seed is UNKNOWABLE. That means
# pruning cannot be made safe against a concurrent run of the same (ds, clf) at
# a different seed. With concurrency, prune ONCE up front (--prune-only) while
# nothing is running, then launch every stream with --no-prune.
PRUNED=0
if [[ $NO_PRUNE -eq 0 ]]; then
    for ds in "${DATASETS[@]}"; do
        for clf in "${CLASSIFIERS[@]}"; do
            for d in "$RESULTS_ROOT"/"$ds"/"$clf"/run_*; do
                [[ -d "$d" ]] || continue
                [[ -f "$d/summary.json" ]] && continue
                echo "  pruning partial run dir: $d"
                [[ $DRY_RUN -eq 0 ]] && rm -rf "$d"
                PRUNED=$((PRUNED + 1))
            done
        done
    done
    echo "pruned $PRUNED partial run dir(s) (scope: ${#DATASETS[@]} ds x ${#CLASSIFIERS[@]} clf)"
    [[ $PRUNE_ONLY -eq 1 ]] && exit 0
else
    echo "prune skipped (--no-prune)"
fi

# --- has this (ds, clf, agent, hard, seed) cell already completed? ----------
cell_done() {
    local ds="$1" clf="$2" agent="$3" hard="$4"
    local label="soft"; [[ "$hard" == "1" ]] && label="hard"
    local d
    for d in "$RESULTS_ROOT"/"$ds"/"$clf"/run_*_"${agent}"_"${label}"; do
        [[ -f "$d/summary.json" ]] || continue
        # seed is not in the dir name — read it from the summary
        grep -q "\"seed\": *${SEED}\b" "$d/summary.json" && return 0
    done
    return 1
}

run_cell() {
    local ds="$1" clf="$2" agent="$3" hard="$4"
    local label="soft"; [[ "$hard" == "1" ]] && label="hard"

    if cell_done "$ds" "$clf" "$agent" "$hard"; then
        echo "  SKIP  $ds / $clf / $agent ($label) — seed $SEED already complete"
        return 0
    fi

    echo ""
    echo ">>> [$label] $agent x $clf x $ds  seed=$SEED  ($(date +%H:%M:%S))"
    if [[ $DRY_RUN -eq 1 ]]; then echo "    (dry-run)"; return 0; fi

    local args=(--dataset "$ds" --agent "$agent" --classifier "$clf"
                --max-steps "$MAX_STEPS" --seed "$SEED")
    # MAB must stay single-worker: the Thompson posterior is shared across
    # samples, so splitting creates independent partial learners.
    [[ "$agent" != "mab" ]] && args+=(--workers "$WORKERS")
    [[ "$hard" == "1" ]] && args+=(--hard-label)
    # proof-checked jump fixup (evm/proof_fixup.py)
    [[ $JUMP_FIXUP -eq 0 ]] && args+=(--no-jump-fixup)

    "$PY" scripts/run_attack_parallel.py "${args[@]}"
}

echo "=== Attack-Resume (workers=$WORKERS, seed=$SEED, max-steps=$MAX_STEPS, root=$RESULTS_ROOT, jump_fixup=$JUMP_FIXUP) ==="
echo "Datasets:    ${DATASETS[*]}"
echo "Classifiers: ${CLASSIFIERS[*]}"

for ds in "${DATASETS[@]}"; do
    echo ""
    echo "############################################"
    echo "  Dataset: $ds ($(date +%H:%M:%S))"
    echo "############################################"
    for clf in "${CLASSIFIERS[@]}"; do
        echo ""
        echo "======== $clf x $ds ========"
        wants random  && run_cell "$ds" "$clf" random 0
        wants mab     && run_cell "$ds" "$clf" mab    0
        wants ga      && run_cell "$ds" "$clf" ga     0
        wants ga_hard && run_cell "$ds" "$clf" ga     1
    done
done

echo ""
echo "=== done (seed $SEED) ==="
