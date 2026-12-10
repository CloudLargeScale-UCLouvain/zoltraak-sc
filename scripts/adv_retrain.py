"""
Retrain a classifier with adversarial augmentation (C_adv).

Builds an augmented malicious training set from:
  - Original train_malicious.txt (2,766 samples)
  - Adversarial versions of the subset (from adv_generate.py)
  - Pads with originals if some subset samples didn't evade

Saves the retrained model to a SEPARATE directory (never overwrites C₀).

Usage:
    python scripts/adv_retrain.py --classifier opcode_histogram \
        --adv-dir data/adv-training/opcode_histogram/

    python scripts/adv_retrain.py --classifier cnn_bytecode \
        --adv-dir data/adv-training/cnn_bytecode/ \
        --agent random --epochs 50 --device cuda

    python scripts/adv_retrain.py --classifier opcode_histogram \
        --adv-dir data/adv-training/opcode_histogram/ \
        --agent ga --tag experiment1

Output:
    models/<classifier>_cadv_<agent>/
        (all standard model files + training_config.json)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

from classifiers.factory import Classifier
from core.config import PROJECT_ROOT
from core.dataset_registry import DATASETS, dataset_paths as get_dataset_paths
from evm.disassembler import normalize_hex


def write_cadv_sample_mapping(classifier_name: str, model_output: Path,
                              test_mal_path: str):
    """After retraining, compute and save test_correct_malicious.txt and
    test_correct_indices.json inside the C_adv directory so that
    adv_evaluate_parallel.py can intersect C₀ ∩ C_adv sample sets.
    """
    with open(test_mal_path) as f:
        all_samples = [normalize_hex(line.strip()) for line in f if line.strip()]

    clf = Classifier.create_from_dir(classifier_name, str(model_output))

    correct_indices = []
    correct_bytecodes = []
    for i, bc in enumerate(all_samples):
        is_mal, _ = clf.predict(bc)
        if is_mal:
            correct_indices.append(i)
            correct_bytecodes.append(bc)

    (model_output / "test_correct_malicious.txt").write_text(
        "\n".join(correct_bytecodes) + "\n")
    (model_output / "test_correct_indices.json").write_text(
        json.dumps(correct_indices))

    print(f"  C_adv correct malicious: {len(correct_indices)}/{len(all_samples)} "
          f"({len(correct_indices) / len(all_samples):.1%})")
    print(f"  Saved test_correct_malicious.txt + test_correct_indices.json")


def build_augmented_trainset(train_mal_path: Path, evasive_path: Path,
                              output_path: Path):
    """Build C_adv training set: original + adversarial augmentation.

    No duplicates: adv_generate.py guarantees exactly n_target evasive
    samples drawn from different source samples than the originals that
    failed. Every sample in evasive_path is unique.

    Returns:
        (n_original, n_adversarial, total)
    """
    # Load original training set
    with open(train_mal_path) as f:
        originals = [normalize_hex(line.strip()) for line in f if line.strip()]
    n_original = len(originals)

    # Load evasive bytecodes
    with open(evasive_path) as f:
        evasive = [normalize_hex(line.strip()) for line in f if line.strip()]
    n_adversarial = len(evasive)

    # Build augmented set: original + adversarial
    augmented = originals + evasive
    total = len(augmented)

    # Write to file
    with open(output_path, "w") as f:
        for bc in augmented:
            f.write(bc + "\n")

    return n_original, n_adversarial, total


def main():
    parser = argparse.ArgumentParser(
        description="Retrain classifier with adversarial augmentation")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()),
                        help="Dataset to use")
    parser.add_argument("--classifier", required=True,
                        choices=["opcode_histogram", "cnn_bytecode",
                                 "eca_efficientnet", "forta_ngram",
                                 "gcn_cfg", "gat_cfg"],
                        help="Classifier to retrain")
    parser.add_argument("--adv-dir", required=True,
                        help="Directory with adv_generate.py output")
    parser.add_argument("--agent", type=str, default=None,
                        help="Agent name (to find evasive_<agent>.txt). "
                             "Auto-detected if only one agent in adv-dir.")
    parser.add_argument("--tag", type=str, default=None,
                        help="Custom tag for output dir (default: agent name)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Custom model output directory")
    # Classifier-specific args (forwarded)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n-folds", type=int, default=None)
    args = parser.parse_args()

    adv_dir = Path(args.adv_dir)
    if not adv_dir.exists():
        print(f"ERROR: adv-dir not found: {adv_dir}")
        print(f"Run adv_generate.py first.")
        sys.exit(1)

    # Auto-detect agent if not specified
    agent = args.agent
    if agent is None:
        evasive_files = list(adv_dir.glob("evasive_*.txt"))
        if len(evasive_files) == 1:
            agent = evasive_files[0].stem.replace("evasive_", "")
            print(f"Auto-detected agent: {agent}")
        elif len(evasive_files) == 0:
            print(f"ERROR: No evasive_*.txt files found in {adv_dir}")
            sys.exit(1)
        else:
            agents = [f.stem.replace("evasive_", "") for f in evasive_files]
            print(f"ERROR: Multiple agents found: {agents}")
            print(f"Specify --agent explicitly.")
            sys.exit(1)

    evasive_path = adv_dir / f"evasive_{agent}.txt"

    if not evasive_path.exists():
        print(f"ERROR: {evasive_path} not found")
        sys.exit(1)

    # Read generation report
    report_path = adv_dir / f"generation_{agent}.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        n_target = report.get("n_target", report.get("n_subset", "?"))
        gen_evasion_rate = report.get("evasion_rate", "?")
    else:
        n_target = "?"
        gen_evasion_rate = "?"

    # Output directory
    tag = args.tag or agent
    if args.output_dir:
        model_output = Path(args.output_dir)
    else:
        model_output = PROJECT_ROOT / "models" / args.dataset / f"{args.classifier}_cadv_{tag}"

    ds_paths = get_dataset_paths(args.dataset)

    print(f"\n=== Adversarial Retraining ===")
    print(f"Classifier:   {args.classifier}")
    print(f"Agent:        {agent}")
    print(f"Target:       {n_target}")
    print(f"Gen evasion:  {gen_evasion_rate}")
    print(f"Output:       {model_output}")

    # Build augmented training set
    train_mal_path = Path(ds_paths["train_malicious"])
    augmented_path = model_output / "train_malicious_cadv.txt"
    model_output.mkdir(parents=True, exist_ok=True)

    n_original, n_adversarial, total = build_augmented_trainset(
        train_mal_path, evasive_path, augmented_path)

    print(f"\n  Augmented training set:")
    print(f"    Original:      {n_original}")
    print(f"    + Adversarial: {n_adversarial} (evasive versions, no duplicates)")
    print(f"    = Total:       {total}")
    print(f"    Saved to: {augmented_path}")

    # Save training config before the actual train() call so downstream
    # tooling (adv_evaluate, adv_reclassify) can resolve the adv-dir / agent
    # from the C_adv directory even during a partial/in-progress retrain.
    # The pipeline's skip-marker is test_correct_malicious.txt (written last
    # by write_cadv_sample_mapping), so this early write never masks a failed
    # retrain.
    config = {
        "classifier": args.classifier,
        "agent": agent,
        "n_original": n_original,
        "n_adversarial": n_adversarial,
        "n_total_malicious": total,
        "augmented_trainset": str(augmented_path),
        "adv_dir": str(adv_dir),
        "model_output": str(model_output),
    }
    (model_output / "training_config.json").write_text(json.dumps(config, indent=2))

    # Retrain
    print(f"\n  Retraining {args.classifier} from scratch...")
    print(f"  (C₀ models in models/{args.classifier}/ are UNCHANGED)\n")

    if args.classifier == "opcode_histogram":
        from classifiers.opcode_histogram.train import train
        train(train_malicious_override=str(augmented_path),
              output_dir_override=str(model_output), dataset_paths=ds_paths)

    elif args.classifier == "cnn_bytecode":
        from classifiers.cnn_bytecode.train import train
        argv = ["--train-benign", ds_paths["train_benign"],
                "--train-malicious", str(augmented_path),
                "--test-benign", ds_paths["test_benign"],
                "--test-malicious", ds_paths["test_malicious"],
                "--output-dir", str(model_output)]
        if args.epochs: argv += ["--epochs", str(args.epochs)]
        if args.batch_size: argv += ["--batch-size", str(args.batch_size)]
        if args.lr: argv += ["--lr", str(args.lr)]
        if args.patience: argv += ["--patience", str(args.patience)]
        if args.device: argv += ["--device", args.device]
        if args.n_folds: argv += ["--n-folds", str(args.n_folds)]
        train(argv)

    elif args.classifier == "eca_efficientnet":
        from classifiers.eca_efficientnet.train import train
        argv = ["--train-benign", ds_paths["train_benign"],
                "--train-malicious", str(augmented_path),
                "--test-benign", ds_paths["test_benign"],
                "--test-malicious", ds_paths["test_malicious"],
                "--output-dir", str(model_output)]
        if args.epochs: argv += ["--epochs", str(args.epochs)]
        if args.batch_size: argv += ["--batch-size", str(args.batch_size)]
        if args.lr: argv += ["--lr", str(args.lr)]
        if args.patience: argv += ["--patience", str(args.patience)]
        if args.device: argv += ["--device", args.device]
        if args.n_folds: argv += ["--n-folds", str(args.n_folds)]
        train(argv)

    elif args.classifier == "forta_ngram":
        from classifiers.forta_ngram.train import train
        train(train_malicious_override=str(augmented_path),
              output_dir_override=str(model_output), dataset_paths=ds_paths)

    elif args.classifier in ("gcn_cfg", "gat_cfg"):
        from classifiers.cfg_gnn.train import train
        model_type = "gcn" if args.classifier == "gcn_cfg" else "gat"
        train(model_type=model_type,
              train_malicious_override=str(augmented_path),
              output_dir_override=str(model_output), dataset_paths=ds_paths)

    # Build sample mapping for C_adv (required by adv_evaluate_parallel.py)
    print(f"\n  Building sample mapping for C_adv on test malicious...")
    write_cadv_sample_mapping(args.classifier, model_output,
                              ds_paths["test_malicious"])

    print(f"\n{'='*60}")
    print(f"  RETRAINING COMPLETE — C_adv for {args.classifier}")
    print(f"{'='*60}")
    print(f"  Model saved to: {model_output}/")
    print(f"  C₀ models in:   models/{args.classifier}/ (UNCHANGED)")
    print(f"\n  Next step:")
    print(f"    python scripts/adv_evaluate.py \\")
    print(f"      --classifier {args.classifier} \\")
    print(f"      --cadv-dir {model_output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
