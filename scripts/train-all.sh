#!/usr/bin/env bash
#
# Train a classifier on all datasets (or a specific one).
#
# Usage:
#   bash scripts/train-all.sh opcode_histogram                          # all datasets
#   bash scripts/train-all.sh cnn_bytecode ponzi                        # single dataset
#   bash scripts/train-all.sh eca_efficientnet phishing1_PhishingHook
#
# 6 panes (one per classifier) is fine for CPU classifiers.
# For GPU classifiers, max 2 concurrent (they share the GPU for training).
#
set -euo pipefail
cd "$(dirname "$0")/.."

CLF="${1:?Usage: $0 <classifier> [dataset]}"
DS="${2:-}"

ALL_DATASETS=(phishing1_PhishingHook phishing2_sizematched rug_pull ponzi honeypots_matched)

if [[ -n "$DS" ]]; then
    DATASETS=("$DS")
else
    DATASETS=("${ALL_DATASETS[@]}")
fi

echo "=== Training $CLF ==="
echo "Datasets: ${DATASETS[*]}"
echo ""

for ds in "${DATASETS[@]}"; do
    echo ">>> $CLF × $ds ($(date +%H:%M:%S))"
    python scripts/train_classifiers.py --dataset "$ds" --classifier "$CLF"

    echo ">>> Build sample mapping: $CLF × $ds"
    python scripts/build_sample_mapping.py --dataset "$ds" --classifiers "$CLF"

    echo ""
done

echo "=== $CLF DONE ($(date +%H:%M:%S)) ==="
