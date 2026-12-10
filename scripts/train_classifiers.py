"""
Train classifiers on a specific dataset.

Usage:
    python scripts/train_classifiers.py --dataset phishing1_PhishingHook --classifier all
    python scripts/train_classifiers.py --dataset rug_pull --classifier cnn_bytecode
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

from core.dataset_registry import DATASETS, ALL_CLASSIFIERS, dataset_paths, model_dir_for


def main():
    parser = argparse.ArgumentParser(description="Train classifiers on a dataset")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()),
                        help="Dataset to train on")
    parser.add_argument("--classifier",
                        choices=ALL_CLASSIFIERS + ["all"], default="all",
                        help="Which classifier to train (default: all)")
    args = parser.parse_args()

    ds = args.dataset
    paths = dataset_paths(ds)
    targets = ALL_CLASSIFIERS if args.classifier == "all" else [args.classifier]

    print(f"=== Training on dataset: {ds} ===")
    print(f"  Train: {paths['train_benign']}")
    print(f"  Test:  {paths['test_benign']}")
    print(f"  Classifiers: {', '.join(targets)}\n")

    for clf_name in targets:
        out_dir = str(model_dir_for(clf_name, ds))

        if clf_name == "opcode_histogram":
            from classifiers.opcode_histogram.train import train as train_oh
            train_oh(output_dir_override=out_dir, dataset_paths=paths)

        elif clf_name == "forta_ngram":
            from classifiers.forta_ngram.train import train as train_forta
            train_forta(output_dir_override=out_dir, dataset_paths=paths)

        elif clf_name == "cnn_bytecode":
            from classifiers.cnn_bytecode.train import train as train_cnn
            train_cnn(["--train-benign", paths["train_benign"],
                       "--train-malicious", paths["train_malicious"],
                       "--test-benign", paths["test_benign"],
                       "--test-malicious", paths["test_malicious"],
                       "--output-dir", out_dir])

        elif clf_name == "eca_efficientnet":
            from classifiers.eca_efficientnet.train import train as train_eca
            train_eca(["--train-benign", paths["train_benign"],
                       "--train-malicious", paths["train_malicious"],
                       "--test-benign", paths["test_benign"],
                       "--test-malicious", paths["test_malicious"],
                       "--output-dir", out_dir])

        elif clf_name == "gcn_cfg":
            from classifiers.cfg_gnn.train import train as train_gnn
            train_gnn(model_type="gcn", output_dir_override=out_dir, dataset_paths=paths)

        elif clf_name == "gat_cfg":
            from classifiers.cfg_gnn.train import train as train_gnn_gat
            train_gnn_gat(model_type="gat", output_dir_override=out_dir, dataset_paths=paths)

        print(f"\n  Model saved to {out_dir}\n")


if __name__ == "__main__":
    main()
