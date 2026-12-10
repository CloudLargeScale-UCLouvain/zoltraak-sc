"""
Build sample mapping: for each classifier, identify which test malicious
samples are correctly classified, and save index mappings for traceability.

Outputs per classifier:
    models/<dataset>/<classifier>/test_correct_malicious.txt
    models/<dataset>/<classifier>/test_correct_indices.json

Global output:
    models/<dataset>/sample_mapping.json

Usage:
    python scripts/build_sample_mapping.py --dataset phishing1_PhishingHook
    python scripts/build_sample_mapping.py --dataset rug_pull --classifiers gcn_cfg gat_cfg
"""

import json
import os
import sys
from pathlib import Path

# CPU only: on a GPU a few borderline ECA predictions flip, which changes the attack set.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

from classifiers.factory import Classifier
from core.dataset_registry import DATASETS, ALL_CLASSIFIERS, dataset_paths, model_dir_for, model_kwargs_for
from evm.disassembler import normalize_hex


def main():
    parser = argparse.ArgumentParser(
        description="Build sample mapping: test_malicious index -> classifier correctness")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--classifiers", nargs="+", default=ALL_CLASSIFIERS,
                        help="Classifier names to evaluate (default: all 6)")
    args = parser.parse_args()

    ds = args.dataset
    paths = dataset_paths(ds)

    # Load all malicious test samples
    test_mal_path = paths["test_malicious"]
    with open(test_mal_path) as f:
        all_samples = [normalize_hex(line.strip()) for line in f if line.strip()]
    n_total = len(all_samples)
    print(f"Loaded {n_total} malicious test samples from {test_mal_path}")

    root = Path(__file__).resolve().parent.parent
    global_mapping = {
        "dataset": ds,
        "total_test_malicious": n_total,
        "source": str(Path(test_mal_path).resolve().relative_to(root)),
        "classifiers": {},
    }
    # keep the entries of classifiers not re-evaluated in this call
    mapping_path = Path(model_dir_for("_dummy", ds)).parent / "sample_mapping.json"
    if mapping_path.exists():
        global_mapping["classifiers"] = json.loads(mapping_path.read_text()).get("classifiers", {})

    for clf_name in args.classifiers:
        print(f"\n--- {clf_name} ---")
        kwargs = model_kwargs_for(clf_name, ds)
        clf = Classifier.create(clf_name, **kwargs)

        correct_indices = []
        correct_bytecodes = []
        for i, bc in enumerate(all_samples):
            is_mal, conf = clf.predict(bc)
            if is_mal:
                correct_indices.append(i)
                correct_bytecodes.append(bc)

        n_correct = len(correct_indices)
        n_misclassified = n_total - n_correct
        print(f"  Correctly classified: {n_correct}/{n_total} "
              f"({n_correct / n_total:.1%})")
        print(f"  Misclassified (FN):   {n_misclassified}")

        # Save per-classifier files
        clf_dir = model_dir_for(clf_name, ds)
        clf_dir.mkdir(parents=True, exist_ok=True)

        correct_path = clf_dir / "test_correct_malicious.txt"
        with open(correct_path, "w") as f:
            for bc in correct_bytecodes:
                f.write(bc + "\n")
        print(f"  Saved {correct_path}")

        indices_path = clf_dir / "test_correct_indices.json"
        indices_path.write_text(json.dumps(correct_indices))
        print(f"  Saved {indices_path}")

        global_mapping["classifiers"][clf_name] = {
            "n_correct": n_correct,
            "indices": correct_indices,
        }

    # Save global mapping
    mapping_path.write_text(json.dumps(global_mapping, indent=2))
    print(f"\nGlobal mapping saved to {mapping_path}")

    # Summary table
    print(f"\n{'='*55}")
    print(f"  {'Classifier':<20} {'Correct':>8} {'Total':>8} {'Rate':>8}")
    print(f"  {'-'*48}")
    for clf_name in args.classifiers:
        entry = global_mapping["classifiers"][clf_name]
        rate = entry["n_correct"] / n_total
        print(f"  {clf_name:<20} {entry['n_correct']:>8} {n_total:>8} {rate:>8.1%}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
