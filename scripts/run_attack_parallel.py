"""
Parallel attack runner — per-sample parallelism within a single (agent, classifier) run.

Splits the sample list across CPU cores, each worker independently creates its own
classifier/agent/AttackRunner instances and attacks its chunk.

This is different from attack-resume.sh, which runs one process per
(agent × classifier) pairs.

Usage:
    python scripts/run_attack_parallel.py --dataset phishing1_PhishingHook --agent mab --classifier opcode_histogram
    python scripts/run_attack_parallel.py --dataset rug_pull --agent ga --classifier cnn_bytecode --workers 14
    python scripts/run_attack_parallel.py --dataset ponzi --agent random --classifier forta_ngram --workers 14
"""

# Force single-threaded math libraries BEFORE any numpy/torch import.
# Parallelism is at the process level — internal threading just causes
# contention. Without this, PyTorch/numpy spawn ~8 threads per worker,
# causing 37+ threads to fight over 28 HW threads.
# Must be set before import because fork-based pools inherit the parent's
# already-initialized OpenMP runtime.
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
import random

import numpy as np
from tqdm import tqdm

from core.config import Config, PROJECT_ROOT
from core.dataset_registry import DATASETS, dataset_paths as get_dataset_paths, model_kwargs_for, model_dir_for
from evm.disassembler import normalize_hex
from evm.mini_evm import evm_backend as _evm_backend

AGENT_CHOICES = ["random", "mab", "ga"]
GPU_CLASSIFIERS = {"cnn_bytecode", "eca_efficientnet", "gcn_cfg", "gat_cfg"}

# Shared counters for cross-process progress tracking.
# multiprocessing.Value is lock-free for single-word increments on most platforms
# and adds ~10ns overhead per sample (vs 10ms–10s per attack). Zero measurable impact.
_shared_done = None
_shared_evasions = None


def _init_shared(done_counter, evasion_counter):
    """Initializer for each worker process — receives the shared counters."""
    global _shared_done, _shared_evasions
    _shared_done = done_counter
    _shared_evasions = evasion_counter


def _worker_attack(args_tuple):
    """Worker function — runs in a separate process.

    Each worker creates its own classifier, agent, and AttackRunner
    to avoid sharing state across processes.
    """
    (chunk_bytecodes, chunk_names, chunk_sample_indices, classifier_name,
     agent_name, max_steps, hard_label, no_minimize, base_seed,
     active_transforms, model_kwargs, jump_fixup, normalize_input, flag_refused) = args_tuple

    # Jump fixup ("proof" or "off"). MUST happen here, in the worker,
    # before get_all_transforms()/Classifier.create(): under multiprocessing spawn
    # the parent's module state is not inherited, so patching there is a no-op.
    if jump_fixup == "proof":
        from evm.proof_fixup import install
        install()

    # Lazy imports inside worker to avoid pickling issues
    import random as _random
    import numpy as _np
    from classifiers.factory import Classifier
    from classifiers.base import HardLabelClassifier, NormalizingClassifier, QueryCountingClassifier
    from transforms.base import get_all_transforms
    from agents.base import create_agent
    from evm.disassembler import normalize_hex as _normalize_hex
    from evm.validator import EVM_MAX_SIZE, is_deployable

    clf = Classifier.create(classifier_name, **model_kwargs)
    if normalize_input:
        clf = NormalizingClassifier(clf, flag_refused=flag_refused)
    if hard_label:
        clf = HardLabelClassifier(clf)

    transforms = get_all_transforms(active=active_transforms)
    agent_kwargs = {}
    if agent_name == "mab":
        agent_kwargs["minimize"] = not no_minimize
    elif agent_name == "ga":
        # GAAgent.attack_sample() reseeds random/np.random from self.seed on every
        # sample, so the run seed must be passed to the agent (its default is 42).
        agent_kwargs["seed"] = base_seed

    # Create agent once per worker — MAB needs to learn across samples.
    agent = create_agent(agent_name, transforms=transforms, classifier=clf,
                         max_steps=max_steps, **agent_kwargs)

    counting_clf = QueryCountingClassifier(clf)
    results = []

    for i, bc in enumerate(chunk_bytecodes):
        # Per-sample seed: sample #N always gets seed base+N regardless of worker count.
        _random.seed(base_seed + chunk_sample_indices[i])
        _np.random.seed(base_seed + chunk_sample_indices[i])
        bc = _normalize_hex(bc)
        original_size = len(bc) // 2
        counting_clf.reset_count()

        # Check if already benign
        is_mal, conf = counting_clf.predict(bc)
        if not is_mal:
            results.append({
                "name": chunk_names[i],
                "evasive": True,
                "steps": 0,
                "queries": counting_clf.query_count,
                "initial_confidence": conf,
                "final_confidence": conf,
                "original_size": original_size,
                "final_size": original_size,
                "bytes_added": 0,
                "budget_used_pct": 0.0,
                "deployable": True,
                "transforms_applied": [],
                "note": "already_benign",
            })
            if _shared_done is not None:
                with _shared_done.get_lock():
                    _shared_done.value += 1
                with _shared_evasions.get_lock():
                    _shared_evasions.value += 1
            continue

        result = agent.attack_sample(bc, counting_clf, max_steps)
        sample_queries = counting_clf.query_count
        result["name"] = chunk_names[i]
        result["queries"] = sample_queries
        result["initial_confidence"] = conf
        result["final_confidence"] = result["confidence_history"][-1]
        result["original_size"] = original_size

        final_bc = result.get("final_bytecode", bc)
        final_size = len(final_bc) // 2
        result["final_size"] = final_size
        result["bytes_added"] = final_size - original_size
        result["budget_used_pct"] = round(
            result["bytes_added"] / max(1, EVM_MAX_SIZE - original_size) * 100, 1
        )

        # Static gas overhead (base opcode gas only; doesn't account for
        # execution frequency — dead-code and loops are misrepresented).
        from core.attack import _static_gas
        original_gas = _static_gas(bc)
        final_gas = _static_gas(final_bc)
        result["original_gas"] = original_gas
        result["final_gas"] = final_gas
        result["gas_added"] = final_gas - original_gas
        result["gas_overhead_pct"] = round(
            result["gas_added"] / max(1, original_gas) * 100, 2
        )

        deployable, reason = is_deployable(final_bc)
        result["deployable"] = deployable
        if not deployable:
            result["deploy_reason"] = reason

        results.append(result)

        if _shared_done is not None:
            with _shared_done.get_lock():
                _shared_done.value += 1
            if result["evasive"]:
                with _shared_evasions.get_lock():
                    _shared_evasions.value += 1

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Parallel adversarial attack (per-sample parallelism)")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()),
                        help="Dataset to attack")
    parser.add_argument("--agent", choices=AGENT_CHOICES, required=True)
    parser.add_argument("--classifier", default="opcode_histogram")
    parser.add_argument("--n", type=int, default=None,
                        help="Number of samples (default: all correctly classified)")
    parser.add_argument("--max-steps", type=int, default=30,
                        help="Step budget per sample (default: 30; use 50 for "
                             "exhaustive Random long-tail coverage)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hard-label", action="store_true",
                        help="Hard-label (decision-based) setting")
    parser.add_argument("--no-minimize", action="store_true",
                        help="MAB agent: disable post-evasion action minimization")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of parallel workers (default: 1 for mab, which must run single-worker; otherwise cpu_count, at most 14 for GPU classifiers)")
    parser.add_argument("--transforms", type=str, default=None,
                        help="Comma-separated list of active transform names (overrides config.ini)")
    # The proof-checked jump fixup (evm/proof_fixup.py) is on by default: only
    # proven jump PUSHes are relocated, and a candidate is accepted only if
    # evm.jump_analysis.check() proves its jumps equivalent to the original's.
    parser.add_argument("--no-jump-fixup", action="store_true",
                        help="disable the proof-checked jump fixup and use value-based "
                             "PUSH classification. Recorded in summary.json.")
    parser.add_argument("--normalize-input", action="store_true",
                        help="normalize every query with evm.normalizer before the "
                             "classifier (defender preprocessing). Recorded in summary.json.")
    parser.add_argument("--flag-refused", action="store_true",
                        help="with --normalize-input: label malicious every input the normalizer "
                             "does not finish (status other than ok). Recorded in summary.json.")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable progress bar")
    args = parser.parse_args()
    if args.flag_refused and not args.normalize_input:
        parser.error("--flag-refused needs --normalize-input")

    # Determine default workers.
    # With OMP_NUM_THREADS=1 in workers, each worker uses exactly 1 CPU thread,
    # so we can safely use more workers without thread oversubscription.
    # GPU classifiers: each worker loads its own model copy (~200-800MB).
    # With 24GB VRAM, 4 copies of even the largest model (ECA ~800MB) fit fine.
    if args.workers is None:
        n_cpus = os.cpu_count() or 1
        if args.agent == "mab":
            # MAB must run single-worker: Thompson Sampling learns a posterior
            # across samples — splitting would create independent partial learners.
            args.workers = 1
        elif args.classifier in GPU_CLASSIFIERS:
            # GPU-Util stays ~1% — bottleneck is CPU-side EVM transforms.
            # Each worker loads its own model copy in VRAM (~200-800MB each).
            # 14 workers × ~800MB = ~11GB, fits in 24GB VRAM.
            args.workers = min(14, n_cpus)
        else:
            args.workers = n_cpus

    if args.classifier in GPU_CLASSIFIERS and args.workers > 6:
        print(f"WARNING: {args.classifier} is a GPU classifier. "
              f"--workers {args.workers} will load {args.workers} model copies in VRAM.")

    # Resolve active transforms (same logic as run_attack.py)
    if args.transforms:
        active_transforms = [t.strip() for t in args.transforms.split(",") if t.strip()]
    else:
        active_transforms = Config.active_transforms()

    ds = args.dataset
    ds_paths = get_dataset_paths(ds)
    model_kwargs = model_kwargs_for(args.classifier, ds)

    print(f"=== Zoltraak-sc Parallel Attack ===")
    print(f"Dataset: {ds}")
    print(f"Agent: {args.agent}, Classifier: {args.classifier}")
    print(f"Workers: {args.workers}, Max steps: {args.max_steps}")
    print(f"Transforms: {len(active_transforms)} active")
    jump_fixup = "off" if args.no_jump_fixup else "proof"
    print(f"Jump fixup: {jump_fixup}")

    # Load samples: common intersection > per-classifier correct > raw test set
    common_path = PROJECT_ROOT / "models" / ds / "test_common_correct_malicious.txt"
    per_clf_path = model_dir_for(args.classifier, ds) / "test_correct_malicious.txt"
    fallback_path = ds_paths["test_malicious"]

    if common_path.exists():
        samples_path = str(common_path)
        print(f"Using common intersection samples: {common_path}")
    elif per_clf_path.exists():
        samples_path = str(per_clf_path)
        print(f"Using per-classifier correct samples: {per_clf_path}")
    else:
        samples_path = fallback_path
        print(f"WARNING: No correct malicious file. Using raw test set.")

    with open(samples_path) as f:
        all_samples = [normalize_hex(line.strip()) for line in f if line.strip()]
    samples = all_samples[:args.n] if args.n else all_samples

    # Load original indices for traceability
    common_indices_path = PROJECT_ROOT / "models" / ds / "test_common_correct_indices.json"
    per_clf_indices_path = model_dir_for(args.classifier, ds) / "test_correct_indices.json"

    indices_path = None
    if common_indices_path.exists():
        indices_path = common_indices_path
    elif per_clf_indices_path.exists():
        indices_path = per_clf_indices_path

    if indices_path:
        with open(indices_path) as f:
            original_indices = json.load(f)
        original_indices = original_indices[:len(samples)]
        sample_names = [f"testmal_{idx:04d}" for idx in original_indices]
        print(f"Loaded {len(samples)} samples (with original indices)")
    else:
        sample_names = [f"sample_{i}" for i in range(len(samples))]
        print(f"WARNING: No indices file. Run build_sample_mapping.py first.")
        print(f"Loaded {len(samples)} samples")

    # Split into chunks
    n_workers = min(args.workers, len(samples))
    chunk_size = len(samples) // n_workers
    remainder = len(samples) % n_workers

    chunks = []
    start = 0
    for w in range(n_workers):
        end = start + chunk_size + (1 if w < remainder else 0)
        chunk_bc = samples[start:end]
        chunk_nm = sample_names[start:end]
        chunk_idx = list(range(start, end))
        chunks.append((
            chunk_bc, chunk_nm, chunk_idx, args.classifier, args.agent,
            args.max_steps, args.hard_label, args.no_minimize, args.seed,
            active_transforms, model_kwargs, jump_fixup, args.normalize_input, args.flag_refused
        ))
        start = end

    print(f"Split {len(samples)} samples into {n_workers} chunks "
          f"({chunk_size}–{chunk_size + (1 if remainder else 0)} per worker)")

    # Shared counters for progress bar
    done_counter = multiprocessing.Value("i", 0)
    evasion_counter = multiprocessing.Value("i", 0)

    # Run parallel attack
    start_time = time.time()
    n_total = len(samples)
    show_progress = not args.no_progress

    if n_workers == 1:
        # Single worker — run in-process, use shared counters for progress
        _init_shared(done_counter, evasion_counter)
        if show_progress:
            # For single worker, we can poll progress in a background thread
            import threading

            worker_result = [None]
            worker_error = [None]

            def _run():
                try:
                    worker_result[0] = _worker_attack(chunks[0])
                except Exception as e:
                    worker_error[0] = e

            t = threading.Thread(target=_run)
            t.start()

            pbar = tqdm(total=n_total, desc="Attacking", unit="sample")
            last_done = 0
            while t.is_alive():
                t.join(timeout=0.5)
                current = done_counter.value
                if current > last_done:
                    pbar.update(current - last_done)
                    ev = evasion_counter.value
                    rate = ev / current * 100 if current > 0 else 0
                    pbar.set_postfix({"evaded": f"{ev}/{current} ({rate:.1f}%)"})
                    last_done = current
            # Final update
            current = done_counter.value
            if current > last_done:
                pbar.update(current - last_done)
            pbar.close()

            if worker_error[0] is not None:
                raise worker_error[0]
            all_worker_results = [worker_result[0]]
        else:
            all_worker_results = [_worker_attack(chunks[0])]
    else:
        # Multi-worker — poll shared counters from main process
        pool = ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_shared,
            initargs=(done_counter, evasion_counter),
        )
        futures = [pool.submit(_worker_attack, chunk) for chunk in chunks]

        if show_progress:
            pbar = tqdm(total=n_total, desc="Attacking", unit="sample")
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
                    # Final update
                    current = done_counter.value
                    if current > last_done:
                        pbar.update(current - last_done)
                    break
                time.sleep(0.5)
            pbar.close()

        all_worker_results = [f.result() for f in futures]
        pool.shutdown(wait=False)

    elapsed = time.time() - start_time

    # Merge results in original sample order
    all_results = []
    for worker_res in all_worker_results:
        all_results.extend(worker_res)

    n = len(all_results)
    n_evasions = sum(1 for r in all_results if r.get("evasive"))
    n_already_benign = sum(1 for r in all_results if r.get("note") == "already_benign")
    n_attacked = n - n_already_benign
    n_undeployable = sum(1 for r in all_results if not r.get("deployable", True))
    evasion_rate = n_evasions / n if n > 0 else 0.0

    conf_drops = []
    steps_used = []
    queries_used = []
    queries_evasions = []
    queries_failures = []
    from collections import Counter
    transform_counts = Counter()
    total_bytes_added = 0
    total_gas_added = 0
    total_original_gas = 0
    gas_overhead_pcts = []
    attacked = []

    for r in all_results:
        if r.get("note") == "already_benign":
            continue
        attacked.append(r)
        if "initial_confidence" in r and "final_confidence" in r:
            conf_drops.append(r["initial_confidence"] - r["final_confidence"])
        steps_used.append(r.get("steps", 0))
        q = r.get("queries", 0)
        queries_used.append(q)
        if r.get("evasive"):
            queries_evasions.append(q)
        else:
            queries_failures.append(q)
        for t_name in r.get("transforms_applied", []):
            transform_counts[t_name] += 1
        total_bytes_added += r.get("bytes_added", 0)
        total_gas_added += r.get("gas_added", 0)
        total_original_gas += r.get("original_gas", 0)
        if "gas_overhead_pct" in r:
            gas_overhead_pcts.append(r["gas_overhead_pct"])

    # Gate instrumentation (summed across all workers' per-sample results).
    _gate_keys = ("n_classifier_flips", "n_gate_reject_tracker",
                  "n_gate_reject_equiv", "n_gate_reject_reclassify")
    gate_sums = {k: int(sum(r.get(k, 0) for r in all_results)) for k in _gate_keys}
    gate_sums["gate_reject_tracker_rate"] = round(
        gate_sums["n_gate_reject_tracker"] / max(1, gate_sums["n_classifier_flips"]), 4)

    summary = {
        # Attack protocol, recorded so a run is self-describing.
        # gate_mode: the equivalence gate runs BEFORE the query, on every
        #   candidate; only gate-valid (deployable) bytecode is ever queried.
        # budget: the budget is denominated in QUERIES on gate-valid candidates;
        #   a gate-rejected candidate costs no query (free retry).
        "protocol": {
            "gate_mode": "before",
            "budget": "queries",
            "query_target": "finalized_deployable",
            "evm_backend": _evm_backend(),
        },
        "n_samples": n,
        "n_evasions": n_evasions,
        "n_already_benign": n_already_benign,
        "n_attacked": n_attacked,
        "n_evasions_from_attack": n_evasions - n_already_benign,
        "evasion_rate": evasion_rate,
        "attack_evasion_rate": (
            (n_evasions - n_already_benign) / n_attacked if n_attacked else 0.0
        ),
        "n_undeployable": n_undeployable,
        "avg_confidence_drop": float(np.mean(conf_drops)) if conf_drops else 0.0,
        "median_confidence_drop": float(np.median(conf_drops)) if conf_drops else 0.0,
        "avg_steps": float(np.mean(steps_used)) if steps_used else 0.0,
        "avg_bytes_added": round(total_bytes_added / max(n_attacked, 1), 1),
        "avg_gas_added": round(total_gas_added / max(n_attacked, 1), 1),
        "avg_gas_overhead_pct": round(
            float(np.mean(gas_overhead_pcts)) if gas_overhead_pcts else 0.0, 2
        ),
        "total_gas_overhead_pct": round(
            total_gas_added / max(1, total_original_gas) * 100, 2
        ),
        "total_queries": int(sum(queries_used)),
        "avg_queries": round(float(np.mean(queries_used)), 1) if queries_used else 0.0,
        "avg_queries_evasions": round(float(np.mean(queries_evasions)), 1) if queries_evasions else 0.0,
        "avg_queries_failures": round(float(np.mean(queries_failures)), 1) if queries_failures else 0.0,
        "transform_usage": dict(transform_counts.most_common()),
        "elapsed_seconds": round(elapsed, 1),
        "agent": args.agent,
        "classifier": args.classifier,
        "max_steps": args.max_steps,
        "workers": n_workers,
        "seed": args.seed,
        # which jump-fixup path this run used
        "jump_fixup": jump_fixup,
        "hard_label": args.hard_label,
        "normalize_input": args.normalize_input,
        "flag_refused": args.flag_refused,
        "dataset": ds,
        "samples_source": str(samples_path),
        "n_samples_total_available": len(all_samples),
        **gate_sums,
    }

    # Print full report (same format as sequential AttackRunner)
    print(f"\n{'='*60}")
    print(f"  ATTACK COMPLETE — {args.agent.upper()} agent ({n_workers} workers)")
    print(f"{'='*60}")

    print(f"\n  Samples:          {n}")
    if n_already_benign > 0:
        print(f"  Already benign:   {n_already_benign}")
    print(f"  Attacked:         {n_attacked}")
    print(f"  Evasions:         {n_evasions}/{n} ({evasion_rate:.1%})")
    if n_attacked > 0:
        print(f"  Attack evasions:  {n_evasions - n_already_benign}/{n_attacked} "
              f"({summary['attack_evasion_rate']:.1%})")
    if n_undeployable > 0:
        print(f"  UNDEPLOYABLE:     {n_undeployable}")

    print(f"\n  Confidence drop:")
    print(f"    Mean:   {summary['avg_confidence_drop']:.4f}")
    print(f"    Median: {summary['median_confidence_drop']:.4f}")
    if conf_drops:
        print(f"    Max:    {max(conf_drops):.4f}")
        print(f"    Min:    {min(conf_drops):.4f}")

    print(f"\n  Steps:    avg={summary['avg_steps']:.1f}, max={args.max_steps}")
    print(f"  Queries:  total={summary['total_queries']}, "
          f"avg={summary['avg_queries']:.1f}/sample")
    if summary['avg_queries_evasions'] > 0 or summary['avg_queries_failures'] > 0:
        print(f"            avg evasions={summary['avg_queries_evasions']:.1f}, "
              f"avg failures={summary['avg_queries_failures']:.1f}")
    print(f"  Size:     avg +{summary['avg_bytes_added']}B added")
    print(f"  Gas:      avg +{summary['avg_gas_added']} "
          f"(avg {summary['avg_gas_overhead_pct']:.1f}% per sample, "
          f"total ratio {summary['total_gas_overhead_pct']:.1f}%)")

    if attacked:
        budgets = [r.get("budget_used_pct", 0) for r in attacked]
        print(f"  Budget:   avg {np.mean(budgets):.0f}% used "
              f"(max {max(budgets):.0f}%)")

    if transform_counts:
        total_apps = sum(transform_counts.values())
        print(f"\n  Transform usage ({total_apps} total applications):")
        for name, count in transform_counts.most_common():
            pct = count / total_apps * 100
            print(f"    {name:25s} {count:5d}  ({pct:4.1f}%)")

    print(f"\n  Time: {elapsed:.1f}s ({elapsed/max(n, 1):.2f}s/sample)")
    print(f"{'='*60}")

    # Save
    run_dir = Config.make_run_dir(args.classifier, args.agent, args.hard_label, dataset=ds)
    output = {"summary": summary, "results": all_results}

    p = Path(run_dir)
    with open(p / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save per-sample results (exclude raw bytecode)
    clean_results = []
    for r in all_results:
        cr = {k: v for k, v in r.items() if k != "final_bytecode"}
        clean_results.append(cr)
    with open(p / "results.json", "w") as f:
        json.dump(clean_results, f, indent=2)

    # Save evasive bytecodes
    evasive = [r for r in all_results if r.get("evasive")]
    if evasive:
        with open(p / "evasive_bytecodes.txt", "w") as f:
            for r in evasive:
                f.write(f"{r.get('final_bytecode', '')}\n")

    print(f"Results saved to {p}/")


if __name__ == "__main__":
    main()
