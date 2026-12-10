"""
Parallel adversarial training evaluation: compare C₀ vs C_adv.

Same functionality as adv_evaluate.py but with per-sample parallelism
for the re-attack step (Step 5). Steps 3-4 (clean accuracy, reclassify)
are fast and stay sequential.

Usage:
    # Clean accuracy only (sequential, fast)
    python scripts/adv_evaluate_parallel.py --classifier opcode_histogram \
        --cadv-dir models/opcode_histogram_cadv_random/ --mode clean

    # Re-attack with parallelism
    python scripts/adv_evaluate_parallel.py --classifier opcode_histogram \
        --cadv-dir models/opcode_histogram_cadv_random/ --mode attack \
        --workers 14

    # Full (clean + parallel re-attack)
    python scripts/adv_evaluate_parallel.py --classifier opcode_histogram \
        --cadv-dir models/opcode_histogram_cadv_random/ --mode full \
        --workers 14
"""

# Force single-threaded math libraries BEFORE any numpy/torch import.
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

import numpy as np
from tqdm import tqdm

from classifiers.base import QueryCountingClassifier
from classifiers.factory import Classifier
from core.config import Config, PROJECT_ROOT
from core.dataset_registry import DATASETS, dataset_paths as get_dataset_paths, model_dir_for, model_kwargs_for
from core.manager import load_dataset
from evm.disassembler import normalize_hex
from transforms.base import get_all_transforms
from agents.base import create_agent


# Re-attack agents for adversarial training, the same three optimizers as the main grid.
# Ordered cheapest-first so the slow GA pass runs last and early cells give a
# usable signal sooner. MAB is forced to workers=1 in the agent loop below --
# splitting its Thompson-Sampling posterior across workers would understate it.
EVALUATED_AGENTS = ["random", "mab", "ga"]
GPU_CLASSIFIERS = {"cnn_bytecode", "eca_efficientnet", "gcn_cfg", "gat_cfg"}

# Shared counters for cross-process progress tracking.
_shared_done = None
_shared_evasions = None


def _init_shared(done_counter, evasion_counter):
    global _shared_done, _shared_evasions
    _shared_done = done_counter
    _shared_evasions = evasion_counter


def _worker_attack(args_tuple):
    """Worker: attack a chunk of samples against a single classifier."""
    (chunk_bytecodes, chunk_names, chunk_sample_indices, classifier_name,
     model_dir, c0_model_kwargs, agent_name, max_steps, base_seed,
     active_transforms) = args_tuple

    # Proof-checked jump fixup, same as run_attack_parallel.py. MUST happen here,
    # in the worker, before get_all_transforms()/Classifier.create().
    from evm.proof_fixup import install
    install()

    import random as _random
    import numpy as _np
    from classifiers.factory import Classifier
    from classifiers.base import QueryCountingClassifier
    from transforms.base import get_all_transforms
    from agents.base import create_agent
    from evm.disassembler import normalize_hex as _normalize_hex

    # Load classifier — either C₀ (model_dir=None) or C_adv (model_dir=path)
    if model_dir is None:
        clf = Classifier.create(classifier_name, **c0_model_kwargs)
    else:
        clf = Classifier.create_from_dir(classifier_name, model_dir)

    transforms = get_all_transforms(active=active_transforms)
    agent_kwargs = {}
    if agent_name == "mab":
        agent_kwargs["minimize"] = True

    agent = create_agent(agent_name, transforms=transforms, classifier=clf,
                         max_steps=max_steps, **agent_kwargs)
    counting_clf = QueryCountingClassifier(clf)
    results = []

    for i, bc in enumerate(chunk_bytecodes):
        _random.seed(base_seed + chunk_sample_indices[i])
        _np.random.seed(base_seed + chunk_sample_indices[i])
        bc = _normalize_hex(bc)
        counting_clf.reset_count()

        is_mal, conf = counting_clf.predict(bc)
        if not is_mal:
            # Target classifier already gets this wrong — record as trivially
            # evasive with the unmodified bytecode as "final".
            results.append({
                "name": chunk_names[i],
                "evasive": True, "steps": 0,
                "queries": counting_clf.query_count,
                "transforms_applied": [],
                "final_bytecode": bc,
                "note": "already_misclassified",
            })
            if _shared_done is not None:
                with _shared_done.get_lock():
                    _shared_done.value += 1
                with _shared_evasions.get_lock():
                    _shared_evasions.value += 1
            continue

        result = agent.attack_sample(bc, counting_clf, max_steps)
        q = counting_clf.query_count
        if result["evasive"] and _shared_evasions is not None:
            with _shared_evasions.get_lock():
                _shared_evasions.value += 1

        # Keep final_bytecode only for evasive samples. Failed attacks don't
        # need the attempted bytecode saved — keeps reattack.json compact.
        entry = {
            "name": chunk_names[i],
            "evasive": result["evasive"],
            "steps": result["steps"],
            "queries": q,
            "transforms_applied": result.get("transforms_applied", []),
        }
        if result["evasive"]:
            entry["final_bytecode"] = result.get("final_bytecode", bc)
        results.append(entry)

        if _shared_done is not None:
            with _shared_done.get_lock():
                _shared_done.value += 1

    return results


def _dump_and_strip_evasive_bytecodes(per_sample: list, out_dir: Path, label: str):
    """Write the evasive final-bytecodes to ``<out_dir>/<label>.txt`` and then
    drop the ``final_bytecode`` field from each entry so it doesn't bloat
    reattack.json. No-op if there are no evasive entries.

    Each line of the written file corresponds to one evasive sample, in the
    same order as per_sample — matching the convention used by the main grid's
    run_attack_parallel.py (evasive_bytecodes.txt).
    """
    evasive_bcs = [e["final_bytecode"] for e in per_sample
                   if e.get("evasive") and e.get("final_bytecode")]

    # Strip from JSON payload regardless of whether we wrote a file.
    for e in per_sample:
        e.pop("final_bytecode", None)

    if not evasive_bcs:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{label}.txt"
    path.write_text("\n".join(evasive_bcs) + "\n")
    print(f"  Saved {len(evasive_bcs)} evasive bytecodes → {path}")


def evaluate_clean_accuracy(clf, clf_name, test_bytecodes, test_labels):
    """Evaluate clean accuracy on the test set."""
    tp = fp = tn = fn = 0
    for bc, label in zip(test_bytecodes, test_labels):
        is_mal, _ = clf.predict(bc)
        pred = 1 if is_mal else 0
        if pred == 1 and label == 1: tp += 1
        elif pred == 1 and label == 0: fp += 1
        elif pred == 0 and label == 0: tn += 1
        elif pred == 0 and label == 1: fn += 1

    n = len(test_labels)
    correct = tp + tn
    accuracy = correct / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "model": clf_name,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "correct_malicious": tp,
        "total_malicious": int(sum(test_labels == 1)),
    }


def parallel_attack(classifier_name, model_dir, c0_model_kwargs, agent_name,
                    bytecodes, names, max_steps, n_workers, seed,
                    active_transforms):
    """Attack samples in parallel. Returns (summary_dict, per_sample_list)."""
    n_total = len(bytecodes)
    n_workers = min(n_workers, n_total)

    # Split into chunks
    chunk_size = n_total // n_workers
    remainder = n_total % n_workers
    chunks = []
    start = 0
    for w in range(n_workers):
        end = start + chunk_size + (1 if w < remainder else 0)
        chunks.append((
            bytecodes[start:end],
            names[start:end],
            list(range(start, end)),
            classifier_name, model_dir, c0_model_kwargs, agent_name, max_steps,
            seed, active_transforms,
        ))
        start = end

    done_counter = multiprocessing.Value("i", 0)
    evasion_counter = multiprocessing.Value("i", 0)

    start_time = time.time()

    # Use fork (not spawn) — same as run_attack_parallel.py. Avoids the
    # memory overhead of spawn (each worker re-imports torch/numpy).
    # IMPORTANT: classifiers must NOT be loaded in the parent process,
    # otherwise CUDA init in parent breaks fork. Workers load their own.
    pool = ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_shared,
        initargs=(done_counter, evasion_counter),
    )
    futures = [pool.submit(_worker_attack, chunk) for chunk in chunks]

    model_label = "C₀" if model_dir is None else "C_adv"
    pbar = tqdm(total=n_total,
                desc=f"  {agent_name}×{model_label}", unit="sample")
    last_done = 0
    while True:
        current = done_counter.value
        if current > last_done:
            pbar.update(current - last_done)
            ev = evasion_counter.value
            rate = ev / current * 100 if current > 0 else 0
            pbar.set_postfix({"evaded": f"{ev}/{current} ({rate:.1f}%)"})
            last_done = current
        if all(f.done() for f in futures):
            current = done_counter.value
            if current > last_done:
                pbar.update(current - last_done)
            break
        time.sleep(0.5)
    pbar.close()

    all_worker_results = [f.result() for f in futures]
    pool.shutdown(wait=False)

    elapsed = time.time() - start_time

    # Merge results
    per_sample = []
    for wr in all_worker_results:
        per_sample.extend(wr)

    n_evasions = sum(1 for r in per_sample if r["evasive"])
    queries_list = [s["queries"] for s in per_sample]
    evasion_rate = n_evasions / n_total if n_total > 0 else 0

    summary = {
        "agent": agent_name,
        "n_samples": n_total,
        "n_evasions": n_evasions,
        "evasion_rate": round(evasion_rate, 4),
        "avg_queries": round(float(np.mean(queries_list)), 1) if queries_list else 0,
        "total_queries": sum(queries_list),
        "elapsed_seconds": round(elapsed, 1),
        "workers": n_workers,
    }

    return summary, per_sample


def main():
    parser = argparse.ArgumentParser(
        description="Parallel adversarial training evaluation: C₀ vs C_adv")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()),
                        help="Dataset name")
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--cadv-dir", required=True,
                        help="Path to C_adv model directory")
    parser.add_argument("--mode", choices=["clean", "attack", "full"],
                        default="full")
    parser.add_argument("--agent", type=str, default=None,
                        choices=EVALUATED_AGENTS,
                        help="Single agent (default: random, mab, ga)")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--n", type=int, default=None,
                        help="Limit number of attack samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--skip-c0", action="store_true",
                        help="Skip re-attacking C₀ (use main-grid data via extract_c0_asr.py instead)")
    args = parser.parse_args()

    cadv_dir = Path(args.cadv_dir)
    if not cadv_dir.exists():
        print(f"ERROR: C_adv directory not found: {cadv_dir}")
        sys.exit(1)

    # Resolve workers
    if args.workers is None:
        n_cpus = os.cpu_count() or 1
        if args.classifier in GPU_CLASSIFIERS:
            args.workers = min(14, n_cpus)
        else:
            args.workers = n_cpus

    # Resolve transforms
    active_transforms = Config.active_transforms()

    ds = args.dataset
    ds_paths = get_dataset_paths(ds)
    c0_kwargs = model_kwargs_for(args.classifier, ds)

    results = {
        "classifier": args.classifier,
        "dataset": ds,
        "cadv_dir": str(cadv_dir),
        "mode": args.mode,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "workers": args.workers,
        "jump_fixup": "proof",
    }
    output_path = Path(args.output) if args.output else cadv_dir / "evaluation_results.json"

    # Load test data
    test_bytecodes, test_labels = load_dataset(ds_paths["test_benign"], ds_paths["test_malicious"])

    print(f"\n=== Adversarial Training Evaluation (parallel) ===")
    print(f"Dataset:    {ds}")
    print(f"Classifier: {args.classifier}")
    print(f"C_adv dir:  {cadv_dir}")
    print(f"Mode:       {args.mode}")
    print(f"Max steps:  {args.max_steps}")
    print(f"Seed:       {args.seed}")
    print(f"Workers:    {args.workers}\n")

    # --- Clean accuracy ---
    # Load classifiers in parent only for clean accuracy (sequential).
    # For attack mode, workers load their own — avoids CUDA fork issues.
    if args.mode in ("clean", "full"):
        print("Loading C₀...")
        c0 = Classifier.create(args.classifier, **c0_kwargs)
        print("Loading C_adv...")
        cadv = Classifier.create_from_dir(args.classifier, str(cadv_dir))

        print(f"\n--- Clean Accuracy (test set: {len(test_bytecodes)} samples) ---\n")

        c0_clean = evaluate_clean_accuracy(c0, "C₀", test_bytecodes, test_labels)
        cadv_clean = evaluate_clean_accuracy(cadv, "C_adv", test_bytecodes, test_labels)

        print(f"  {'Model':<8} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Corr Mal':>10}")
        print(f"  {'-'*52}")
        for m in [c0_clean, cadv_clean]:
            print(f"  {m['model']:<8} {m['accuracy']:>8.4f} {m['precision']:>8.4f} "
                  f"{m['recall']:>8.4f} {m['f1']:>8.4f} "
                  f"{m['correct_malicious']:>4}/{m['total_malicious']}")

        delta_acc = cadv_clean["accuracy"] - c0_clean["accuracy"]
        print(f"\n  Accuracy delta (C_adv - C₀): {delta_acc:+.4f}")
        if abs(delta_acc) > 0.05:
            print(f"  WARNING: >5% accuracy change from adversarial training!")

        results["clean_accuracy"] = {"c0": c0_clean, "cadv": cadv_clean,
                                      "delta_accuracy": round(delta_acc, 4)}

    # --- Re-attack ---
    if args.mode in ("attack", "full"):
        print(f"\n--- Parallel Re-Attack Evaluation ---\n")

        # Build the attack sample set. We intersect the "C₀ side" (what the main grid
        # used or the per-classifier correct set) with C_adv-correct so the
        # re-attack numbers land on the same samples the main grid attacked.
        #
        # Preferred: 6-way common intersection (models/<ds>/test_common_*.txt)
        # — this is exactly what the main grid attacked, making C₀ numbers extracted
        # from the main grid directly comparable to the C_adv re-attack numbers.
        #
        # Fallback: this classifier's per-classifier C₀-correct set. Only
        # used when the 6-way file is missing (warn the user in that case).
        common_intersection_path = PROJECT_ROOT / "models" / ds / "test_common_correct_malicious.txt"
        per_clf_correct_path = model_dir_for(args.classifier, ds) / "test_correct_malicious.txt"
        cadv_correct_path = cadv_dir / "test_correct_malicious.txt"

        if common_intersection_path.exists():
            c0_side_path = common_intersection_path
            c0_side_label = "6-way common intersection (matches the main grid)"
        elif per_clf_correct_path.exists():
            c0_side_path = per_clf_correct_path
            c0_side_label = "per-classifier C₀-correct (6-way missing)"
            print(f"  WARNING: using per-classifier C₀ set; C₀ numbers from "
                  f"extract_c0_asr.py will cover a subset of this set.")
        else:
            print(f"ERROR: neither {common_intersection_path} nor {per_clf_correct_path} exists. "
                  f"Run build_sample_mapping.py and compute_intersection.py first.")
            sys.exit(1)

        if not cadv_correct_path.exists():
            print(f"ERROR: {cadv_correct_path} missing. Retrain should have produced it.")
            sys.exit(1)

        with open(c0_side_path) as f:
            c0_attack_samples = [normalize_hex(line.strip())
                                 for line in f if line.strip()]
        with open(cadv_correct_path) as f:
            cadv_attack_samples = [normalize_hex(line.strip())
                                   for line in f if line.strip()]

        common_samples = sorted(set(c0_attack_samples) & set(cadv_attack_samples))

        if args.n:
            common_samples = common_samples[:args.n]

        # Map bytecodes back to their indices in the original test set so
        # every sample gets a stable testmal_XXXX name (same naming the main grid used).
        test_mal_path = Path(ds_paths["test_malicious"])
        bc_to_index = {}
        with open(test_mal_path) as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if line:
                    bc_to_index[normalize_hex(line)] = idx
        common_names = [f"testmal_{bc_to_index[bc]:04d}" if bc in bc_to_index
                        else f"sample_{i}" for i, bc in enumerate(common_samples)]

        # Log the sample provenance so reattack.json is self-describing.
        results["attack_sample_set"] = {
            "c0_side": str(c0_side_path),
            "c0_side_label": c0_side_label,
            "cadv_side": str(cadv_correct_path),
            "n_c0_side": len(c0_attack_samples),
            "n_cadv_side": len(cadv_attack_samples),
            "n_common": len(common_samples),
        }

        print(f"  C₀ side ({c0_side_label}): {len(c0_attack_samples)} samples")
        print(f"  C_adv correct malicious:  {len(cadv_attack_samples)} samples")
        print(f"  Common (used for attack): {len(common_samples)} samples")

        agents = [args.agent] if args.agent else EVALUATED_AGENTS
        # MAB needs 1 worker for Thompson Sampling learning
        mab_workers = 1

        # Evasive bytecodes from each (model × agent) attack get written here,
        # one file per (c0|cadv)_<agent>. Matches the main grid's evasive_bytecodes.txt
        # layout so verify_equivalence.py and similar tooling work on both.
        evasive_dir = output_path.parent / "evasive"

        attack_results = {"c0": [], "cadv": []}

        for agent_name in agents:
            workers = mab_workers if agent_name == "mab" else args.workers
            print(f"\n  --- Agent: {agent_name} ({workers} workers) ---")

            if args.skip_c0:
                print(f"  Skipping C₀ attack (--skip-c0). Run extract_c0_asr.py to merge main-grid numbers.")
            else:
                print(f"  Attacking C₀ ({len(common_samples)} samples)...")
                c0_summary, c0_per_sample = parallel_attack(
                    args.classifier, None, c0_kwargs, agent_name, common_samples,
                    common_names, args.max_steps, workers, args.seed,
                    active_transforms)
                _dump_and_strip_evasive_bytecodes(
                    c0_per_sample, evasive_dir, f"c0_{agent_name}")
                c0_summary["per_sample"] = c0_per_sample
                attack_results["c0"].append(c0_summary)

            print(f"  Attacking C_adv ({len(common_samples)} samples)...")
            cadv_summary, cadv_per_sample = parallel_attack(
                args.classifier, str(cadv_dir), c0_kwargs, agent_name,
                common_samples, common_names, args.max_steps, workers,
                args.seed, active_transforms)
            _dump_and_strip_evasive_bytecodes(
                cadv_per_sample, evasive_dir, f"cadv_{agent_name}")
            cadv_summary["per_sample"] = cadv_per_sample
            attack_results["cadv"].append(cadv_summary)

            # Save after each agent so a crash mid-campaign preserves done agents.
            results["attack"] = attack_results
            output_path.write_text(json.dumps(results, indent=2))
            print(f"  [saved intermediate results → {output_path}]")

        # Print comparison table
        print(f"\n{'='*70}")
        if args.skip_c0:
            print(f"  C_adv ATTACK RESULTS ({args.classifier}) — C₀ skipped")
            print(f"{'='*70}")
            print(f"  {'Agent':<10} {'C_adv evasion':>14}")
            print(f"  {'-'*30}")
            for cadv_r in attack_results["cadv"]:
                s = f"{cadv_r['n_evasions']}/{cadv_r['n_samples']} ({cadv_r['evasion_rate']:.1%})"
                print(f"  {cadv_r['agent']:<10} {s:>14}")
        else:
            print(f"  ATTACK COMPARISON — C₀ vs C_adv ({args.classifier})")
            print(f"{'='*70}")
            print(f"  {'Agent':<10} {'C₀ evasion':>14} {'C_adv evasion':>14} {'Δ':>10}")
            print(f"  {'-'*50}")
            for c0_r, cadv_r in zip(attack_results["c0"], attack_results["cadv"]):
                delta = cadv_r["evasion_rate"] - c0_r["evasion_rate"]
                c0_str = f"{c0_r['n_evasions']}/{c0_r['n_samples']} ({c0_r['evasion_rate']:.1%})"
                cadv_str = f"{cadv_r['n_evasions']}/{cadv_r['n_samples']} ({cadv_r['evasion_rate']:.1%})"
                print(f"  {c0_r['agent']:<10} {c0_str:>14} {cadv_str:>14} {delta:>+10.1%}")
            print(f"\n  Negative Δ = adversarial training helped.")
        print(f"{'='*70}")

        results["attack"] = attack_results

    # Final save
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
