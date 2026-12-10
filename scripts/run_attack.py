"""
Run adversarial attack with common configurations.

Usage:
    python scripts/run_attack.py --dataset phishing1_PhishingHook \\
        --classifier opcode_histogram --agent random --max-steps 30
    python scripts/run_attack.py --dataset rug_pull \\
        --classifier cnn_bytecode --agent mab --max-steps 30
    python scripts/run_attack.py --dataset ponzi \\
        --classifier gat_cfg --agent ga --max-steps 30 --hard-label
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import random
import numpy as np

from core.config import Config, PROJECT_ROOT
from core.manager import SampleManager
from core.dataset_registry import DATASETS, model_dir_for, model_kwargs_for
from classifiers.factory import Classifier
from classifiers.base import HardLabelClassifier
from transforms.base import get_all_transforms
from agents.base import create_agent
from core.attack import AttackRunner
from evm.disassembler import normalize_hex


AGENT_CHOICES = ["random", "mab", "ga"]


def main():
    parser = argparse.ArgumentParser(description="Run adversarial attack")
    parser.add_argument("--agent", choices=AGENT_CHOICES, default="random")
    parser.add_argument("--classifier", default="opcode_histogram")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), required=True,
                        help="Load the classifier from models/<dataset>/<classifier>/ and use "
                             "that dir's test_correct_malicious.txt as the sample source.")
    parser.add_argument("--n", type=int, default=None,
                        help="Number of samples (default: all correctly classified)")
    parser.add_argument("--sample-limit", type=int, default=None,
                        help="Cap on the number of samples after loading. Alias for "
                             "--n; useful for smoke tests where the existing call site "
                             "already passes --n for something else.")
    parser.add_argument("--max-steps", type=int, default=30,
                        help="Step budget per sample (default: 30; use 50 for "
                             "exhaustive Random long-tail coverage)")
    parser.add_argument("--samples", type=str, default=None,
                        help="Path to samples file (overrides auto-detection)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hard-label", action="store_true",
                        help="Hard-label (decision-based) setting: hide confidence scores")
    parser.add_argument("--no-minimize", action="store_true",
                        help="MAB agent: disable post-evasion action minimization")
    parser.add_argument("--no-jump-fixup", action="store_true",
                        help="disable the proof-checked jump fixup (evm/proof_fixup.py), "
                             "which is on by default")
    parser.add_argument("--transforms", type=str, default=None,
                        help="Comma-separated list of active transform names (overrides config.ini)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== Zoltraak-sc Attack ===")
    print(f"Agent: {args.agent}, Classifier: {args.classifier}")
    print(f"Samples: {args.n}, Max steps: {args.max_steps}")

    # Jump fixup: the proof-checked fixup is on by default. It MUST be
    # installed before get_all_transforms()/Classifier.create() so the
    # transforms bind the patched _find_jump_push_indices.
    if args.no_jump_fixup:
        print("Jump fixup: OFF (value-based PUSH classification)")
    else:
        from evm.proof_fixup import install
        install()
        print("Jump fixup: proof-checked (evm/proof_fixup.py)")

    # Load
    clf_kwargs = model_kwargs_for(args.classifier, args.dataset) if args.dataset else {}
    clf = Classifier.create(args.classifier, **clf_kwargs)
    if args.hard_label:
        clf = HardLabelClassifier(clf)
        print(f"Hard-label mode: confidence scores hidden (binary feedback only)")
    if args.transforms:
        active = [t.strip() for t in args.transforms.split(",") if t.strip()]
    else:
        active = Config.active_transforms()
    transforms = get_all_transforms(active=active)
    if active is not None:
        print(f"Active transforms: {', '.join(t.name for t in transforms)}")
    print(f"Transforms: {len(transforms)} available")

    # Load samples — prefer correctly-classified malicious samples
    if args.samples:
        samples_path = Path(args.samples)
    else:
        # Look for classifier-specific correctly-classified file
        if args.dataset:
            correct_path = model_dir_for(args.classifier, args.dataset) / "test_correct_malicious.txt"
        else:
            correct_path = PROJECT_ROOT / "models" / args.classifier / "test_correct_malicious.txt"
        if not correct_path.exists():
            sys.exit(f"{correct_path} not found: run scripts/build_sample_mapping.py first.")
        samples_path = correct_path
        print(f"Using correctly-classified malicious samples: {correct_path}")

    with open(samples_path) as f:
        all_samples = [normalize_hex(line.strip()) for line in f if line.strip()]
    limit = args.sample_limit if args.sample_limit is not None else args.n
    samples = all_samples[:limit] if limit else all_samples

    # Load original test_malicious.txt indices for traceability
    if args.dataset:
        indices_path = model_dir_for(args.classifier, args.dataset) / "test_correct_indices.json"
    else:
        indices_path = PROJECT_ROOT / "models" / args.classifier / "test_correct_indices.json"
    if not args.samples and indices_path.exists():
        with open(indices_path) as f:
            original_indices = json.load(f)
        original_indices = original_indices[:len(samples)]
        sample_names = [f"testmal_{idx:04d}" for idx in original_indices]
        print(f"Loaded {len(samples)} samples from {samples_path.name} "
              f"(original indices from test_correct_indices.json)")
    else:
        sample_names = None
        if not args.samples:
            print(f"WARNING: No test_correct_indices.json for {args.classifier}. "
                  f"Run build_sample_mapping.py first for traceability.")
        print(f"Loaded {len(samples)} samples from {samples_path.name}")

    # Create agent
    agent_kwargs = {}
    if args.agent == "mab":
        agent_kwargs["minimize"] = not args.no_minimize
    agent = create_agent(args.agent, transforms=transforms, classifier=clf,
                         max_steps=args.max_steps, **agent_kwargs)

    # Run attack
    print(f"\nRunning attack...")
    start_time = time.time()

    runner = AttackRunner(agent=agent, classifier=clf, max_steps=args.max_steps)
    output = runner.run(samples, names=sample_names)

    # Save — each run gets its own directory (auto-incremented)
    run_dir = Config.make_run_dir(args.classifier, args.agent, args.hard_label, dataset=args.dataset)

    # Add run config to summary for traceability
    output["summary"]["classifier"] = args.classifier
    output["summary"]["samples_source"] = str(samples_path)
    output["summary"]["seed"] = args.seed
    output["summary"]["hard_label"] = args.hard_label
    output["summary"]["dataset"] = args.dataset
    output["summary"]["jump_fixup"] = "off" if args.no_jump_fixup else "proof"
    output["summary"]["n_samples_total_available"] = len(all_samples)

    runner.save_results(output, str(run_dir))


if __name__ == "__main__":
    main()
