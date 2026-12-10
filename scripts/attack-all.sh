#!/usr/bin/env bash
#
# Attack all classifiers on all datasets (or a specific one).
# Loop order: datasets → classifiers → agents.
# Runs 4 agent configs: random, mab, ga (soft), ga (hard).
#
# MAB auto-drops to 1 worker (no --workers passed).
# Other agents use $WORKERS.
#
# Requires: train-all.sh + compute_intersection.py already done.
#
# Usage:
#   bash scripts/attack-all.sh 14                                                          # everything
#   bash scripts/attack-all.sh 14 --dataset ponzi                                          # one dataset
#   bash scripts/attack-all.sh 14 --classifiers opcode_histogram forta_ngram cnn_bytecode  # pane 1
#   bash scripts/attack-all.sh 14 --classifiers gcn_cfg gat_cfg eca_efficientnet           # pane 2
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

WORKERS="${1:?Usage: $0 <workers> [--dataset NAME] [--classifiers CLF1 CLF2 ...] [--seed N]}"
shift
MAX_STEPS=30
SEED=42

ALL_DATASETS=(phishing1_PhishingHook phishing2_sizematched rug_pull ponzi honeypots_matched)
ALL_CLASSIFIERS=(opcode_histogram forta_ngram cnn_bytecode eca_efficientnet gcn_cfg gat_cfg)

DATASETS=()
CLASSIFIERS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASETS+=("$2"); shift 2 ;;
        --classifiers) shift; while [[ $# -gt 0 && "$1" != --* ]]; do CLASSIFIERS+=("$1"); shift; done ;;
        --seed) SEED="$2"; shift 2 ;;
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

[[ ${#DATASETS[@]} -eq 0 ]] && DATASETS=("${ALL_DATASETS[@]}")
[[ ${#CLASSIFIERS[@]} -eq 0 ]] && CLASSIFIERS=("${ALL_CLASSIFIERS[@]}")

echo "=== Attack-All (workers=$WORKERS, seed=$SEED, max-steps=$MAX_STEPS) ==="
echo "Datasets:    ${DATASETS[*]}"
echo "Classifiers: ${CLASSIFIERS[*]}"
echo ""

for ds in "${DATASETS[@]}"; do
    echo "############################################"
    echo "  Dataset: $ds ($(date +%H:%M:%S))"
    echo "############################################"

    for clf in "${CLASSIFIERS[@]}"; do
        echo ""
        echo "======== $clf × $ds ========"

        for agent in random mab ga; do
            echo ""
            echo ">>> [soft] $agent × $clf × $ds ($(date +%H:%M:%S))"
            if [[ "$agent" == "mab" ]]; then
                python scripts/run_attack_parallel.py \
                    --dataset "$ds" --agent "$agent" --classifier "$clf" \
                    --max-steps "$MAX_STEPS" --seed "$SEED"
            else
                python scripts/run_attack_parallel.py \
                    --dataset "$ds" --agent "$agent" --classifier "$clf" \
                    --max-steps "$MAX_STEPS" --workers "$WORKERS" --seed "$SEED"
            fi
        done

        echo ""
        echo ">>> [hard] ga × $clf × $ds ($(date +%H:%M:%S))"
        python scripts/run_attack_parallel.py \
            --dataset "$ds" --agent ga --classifier "$clf" \
            --hard-label --max-steps "$MAX_STEPS" --workers "$WORKERS" --seed "$SEED"
    done

    echo ""
    echo "  Dataset $ds DONE ($(date +%H:%M:%S))"
    echo ""
done

echo "=== ALL DONE ($(date +%H:%M:%S)) ==="
