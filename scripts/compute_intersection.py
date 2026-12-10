"""
Compute the intersection of correctly classified malicious test samples
across ALL 6 classifiers for a given dataset.

This ensures the same samples are attacked regardless of which classifier
is targeted, making ASR numbers directly comparable.

Requires: build_sample_mapping.py to have been run first for all classifiers.

Outputs:
    models/<dataset>/test_common_correct_malicious.txt
    models/<dataset>/test_common_correct_indices.json

Usage:
    python scripts/compute_intersection.py --dataset phishing1_PhishingHook
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

from core.dataset_registry import DATASETS, ALL_CLASSIFIERS, dataset_paths, model_dir_for, PROJECT_ROOT
from evm.disassembler import normalize_hex


def main():
    parser = argparse.ArgumentParser(
        description="Compute intersection of correctly classified malicious across all classifiers")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--classifiers", nargs="+", default=ALL_CLASSIFIERS,
                        help="Classifiers to intersect (default: all 6). Narrow this ONLY for "
                             "probe datasets: an intersection over a subset is a different, "
                             "larger attack set and its ASR is not comparable to a 6-way cell.")
    args = parser.parse_args()
    classifiers = args.classifiers

    ds = args.dataset
    paths = dataset_paths(ds)

    # Load all malicious test samples
    with open(paths["test_malicious"]) as f:
        all_samples = [normalize_hex(line.strip()) for line in f if line.strip()]
    n_total = len(all_samples)
    print(f"Dataset: {ds}")
    print(f"Total malicious test samples: {n_total}\n")

    # Load per-classifier correct indices
    all_correct_sets = {}
    for clf_name in classifiers:
        indices_path = model_dir_for(clf_name, ds) / "test_correct_indices.json"
        if not indices_path.exists():
            print(f"ERROR: {indices_path} not found. Run build_sample_mapping.py first.")
            sys.exit(1)
        indices = set(json.loads(indices_path.read_text()))
        all_correct_sets[clf_name] = indices
        print(f"  {clf_name:<20} {len(indices):>5} correct ({len(indices)/n_total:.1%})")

    # Compute intersection
    common_indices = sorted(set.intersection(*all_correct_sets.values()))
    n_common = len(common_indices)
    print(f"\n  Intersection:         {n_common:>5} samples ({n_common/n_total:.1%})")

    # Save
    ds_dir = PROJECT_ROOT / "models" / ds
    ds_dir.mkdir(parents=True, exist_ok=True)

    common_path = ds_dir / "test_common_correct_malicious.txt"
    with open(common_path, "w") as f:
        for idx in common_indices:
            f.write(all_samples[idx] + "\n")
    print(f"\n  Saved {common_path}")

    indices_path = ds_dir / "test_common_correct_indices.json"
    indices_path.write_text(json.dumps(common_indices))
    print(f"  Saved {indices_path}")

    # Per-classifier loss from intersection
    print(f"\n  Per-classifier samples lost by intersection:")
    for clf_name in classifiers:
        own = len(all_correct_sets[clf_name])
        lost = own - n_common
        print(f"    {clf_name:<20} {own:>5} -> {n_common:>5} (lost {lost})")


if __name__ == "__main__":
    main()
