"""
Re-classify existing evasive samples against a hardened model (C_adv).

Takes evasive_bytecodes.txt from a Run 5 attack directory and checks how
many still evade C_adv (without re-optimizing — just re-classify).

This answers: "Does adversarial training make C_adv robust against the
specific adversarial examples that fooled C₀?"

Usage:
    # Single run directory
    python scripts/adv_reclassify.py --classifier opcode_histogram \
        --cadv-dir models/opcode_histogram_cadv_random/ \
        --run-dir results/opcode_histogram/run_v5/run_004

    # All run_v5 runs for a classifier
    python scripts/adv_reclassify.py --classifier opcode_histogram \
        --cadv-dir models/opcode_histogram_cadv_random/ \
        --run-dir results/opcode_histogram/run_v5/

    # Batch: all classifiers at once
    python scripts/adv_reclassify.py --classifier opcode_histogram \
        --cadv-dir models/opcode_histogram_cadv_random/ \
        --run-dir results/opcode_histogram/run_v5/ \
        --output results/opcode_histogram/run_v5/reclassify_cadv.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

from classifiers.base import BaseClassifier
from core.config import Config, PROJECT_ROOT
from core.dataset_registry import DATASETS
from evm.disassembler import normalize_hex


def load_classifier_from_dir(classifier_name: str, model_dir: str) -> BaseClassifier:
    """Load a classifier with a custom model directory."""
    if classifier_name == "opcode_histogram":
        from classifiers.opcode_histogram.model import OpcodeHistogramClassifier
        return OpcodeHistogramClassifier(model_path=str(Path(model_dir) / "rf_model.joblib"))
    elif classifier_name == "cnn_bytecode":
        from classifiers.cnn_bytecode.model import BytecodeCNNClassifier
        return BytecodeCNNClassifier(model_dir=model_dir)
    elif classifier_name == "eca_efficientnet":
        from classifiers.eca_efficientnet.model import ECAEfficientNetClassifier
        return ECAEfficientNetClassifier(model_dir=model_dir)
    elif classifier_name == "forta_ngram":
        from classifiers.forta_ngram.model import FortaNgramClassifier
        return FortaNgramClassifier(model_dir=model_dir)
    elif classifier_name in ("gcn_cfg", "gat_cfg"):
        from classifiers.cfg_gnn.model import CfgGnnClassifier
        model_type = "gcn" if classifier_name == "gcn_cfg" else "gat"
        return CfgGnnClassifier(model_type=model_type,
                                model_path=str(Path(model_dir) / "model.pt"))
    else:
        raise ValueError(f"Unknown classifier: {classifier_name}")


def reclassify_run(cadv: BaseClassifier, run_dir: Path) -> dict:
    """Re-classify evasive_bytecodes.txt from one run against C_adv.

    Returns:
        Dict with agent name, counts, and still-evasive rate.
    """
    evasive_path = run_dir / "evasive_bytecodes.txt"
    summary_path = run_dir / "summary.json"

    if not evasive_path.exists():
        return None

    # Read evasive bytecodes
    with open(evasive_path) as f:
        evasive_samples = [normalize_hex(line.strip()) for line in f if line.strip()]

    if not evasive_samples:
        return None

    # Read original summary for context
    agent = "unknown"
    original_n_samples = 0
    original_evasion_rate = 0
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        agent = summary.get("agent", "unknown")
        original_n_samples = summary.get("n_samples", 0)
        original_evasion_rate = summary.get("evasion_rate", 0)

    # Re-classify each evasive sample with C_adv
    still_evasive = 0
    now_detected = 0

    for bc in evasive_samples:
        is_mal, conf = cadv.predict(bc)
        if not is_mal:
            still_evasive += 1
        else:
            now_detected += 1

    n_evasive = len(evasive_samples)
    still_rate = still_evasive / n_evasive if n_evasive > 0 else 0

    return {
        "run_dir": str(run_dir),
        "agent": agent,
        "original_n_samples": original_n_samples,
        "original_n_evasive": n_evasive,
        "original_evasion_rate": round(original_evasion_rate, 4),
        "still_evasive": still_evasive,
        "now_detected": now_detected,
        "still_evasive_rate": round(still_rate, 4),
        "detection_gain": now_detected,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Re-classify evasive samples against C_adv")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()),
                        help="Dataset name")
    parser.add_argument("--classifier", required=True,
                        help="Classifier name (e.g., opcode_histogram)")
    parser.add_argument("--cadv-dir", required=True,
                        help="Path to C_adv model directory")
    parser.add_argument("--run-dir", required=True,
                        help="Path to a run directory (or parent containing run_XXX subdirs)")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results JSON to this path")
    args = parser.parse_args()

    cadv_dir = Path(args.cadv_dir)
    run_dir = Path(args.run_dir)

    if not cadv_dir.exists():
        print(f"ERROR: C_adv directory not found: {cadv_dir}")
        sys.exit(1)

    print(f"\n=== Re-classify Evasive Samples Against C_adv ===")
    print(f"Classifier: {args.classifier}")
    print(f"C_adv dir:  {cadv_dir}")
    print(f"Run dir:    {run_dir}\n")

    # Load C_adv
    print("Loading C_adv...")
    cadv = load_classifier_from_dir(args.classifier, str(cadv_dir))

    # Find run directories
    if (run_dir / "evasive_bytecodes.txt").exists():
        # Single run directory
        run_dirs = [run_dir]
    else:
        # Parent directory containing run_XXX subdirs
        run_dirs = sorted([d for d in run_dir.iterdir()
                          if d.is_dir() and (d / "evasive_bytecodes.txt").exists()])

    if not run_dirs:
        print(f"ERROR: No evasive_bytecodes.txt found in {run_dir}")
        sys.exit(1)

    print(f"Found {len(run_dirs)} run(s) with evasive samples.\n")

    # Re-classify each run
    all_results = []
    for rd in run_dirs:
        result = reclassify_run(cadv, rd)
        if result:
            all_results.append(result)
            print(f"  {rd.name:10s} | agent={result['agent']:8s} | "
                  f"evasive: {result['original_n_evasive']:>4d} → "
                  f"still evasive: {result['still_evasive']:>4d} "
                  f"({result['still_evasive_rate']:.1%}) | "
                  f"now detected: {result['now_detected']}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"  RECLASSIFICATION SUMMARY — C_adv ({args.classifier})")
    print(f"{'='*70}")
    print(f"  {'Agent':<10} {'Orig evasive':>14} {'Still evasive':>15} {'Now detected':>14} {'Detection':>10}")
    print(f"  {'-'*65}")

    for r in all_results:
        orig = r["original_n_evasive"]
        still = r["still_evasive"]
        detected = r["now_detected"]
        det_pct = detected / orig if orig > 0 else 0
        print(f"  {r['agent']:<10} {orig:>14d} {still:>10d} ({r['still_evasive_rate']:.1%})"
              f" {detected:>14d} {det_pct:>9.1%}")

    print(f"\n  'Now detected' = samples that fooled C₀ but are caught by C_adv.")
    print(f"  Higher detection % = adversarial training helped more.")
    print(f"{'='*70}")

    # Save results
    output_path = args.output or str(run_dir / "reclassify_cadv.json")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(all_results, indent=2))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
