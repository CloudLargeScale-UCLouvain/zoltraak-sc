"""
Generate adversarial training samples.

Selects a random subset from train_malicious.txt, attacks it with a chosen
agent against C₀, and saves the evasive bytecodes for adversarial retraining.

Usage:
    python scripts/adv_generate.py --classifier opcode_histogram --agent random
    python scripts/adv_generate.py --classifier cnn_bytecode --agent mab --proportion 0.3
    python scripts/adv_generate.py --classifier opcode_histogram --agent cmaes --max-steps 100

Parallel mode: pass --workers N (N > 1) to attack samples in parallel.
The pool is walked in shuffled order in batches; attacks stop once the
target count of evasive samples is reached. Batched parallelism preserves
the "first N evasives in shuffled order" semantics of the serial version.
MAB is inherently sequential (online learning) and auto-drops to 1 worker.

If some samples fail to evade, fresh samples are drawn from the remaining pool
until the target count is reached (or the pool is exhausted). No duplicates.

Output:
    data/adv-training/<classifier>/
        evasive_<agent>.txt             — adversarial bytecodes that evaded C₀
        evasive_<agent>_indices.json    — source indices for reproducibility
        generation_<agent>.json         — attack report (evasion rate, queries, etc.)
"""

# Force single-threaded math libraries BEFORE any numpy/torch import.
# Must be set before import because fork-based pools inherit the parent's
# already-initialized OpenMP runtime. Without this, --workers N spawns N
# processes that each open one thread per core: measured 41 workers x 41 threads
# = ~1680 threads on a 40-core box, load average 1177, i.e. pure context-switch
# thrash. run_attack_parallel.py and adv_evaluate_parallel.py already do this;
# adv_generate.py was the one entry point that did not.
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

from classifiers.base import HardLabelClassifier, QueryCountingClassifier
from classifiers.factory import Classifier
from core.config import Config, PROJECT_ROOT
from core.dataset_registry import DATASETS, dataset_paths as get_dataset_paths, model_kwargs_for
from evm.disassembler import normalize_hex
from transforms.base import get_all_transforms
from agents.base import create_agent


EVALUATED_AGENTS = ["random", "mab", "ga"]

# Shared counters set inside each worker by _init_progress. Using module
# globals lets workers bump counters with a low-overhead lock, rather than
# passing counters through the return channel.
_SHARED_DONE = None
_SHARED_EVASIVE = None


def _init_progress(done, evasive):
    """ProcessPoolExecutor initializer — runs once per worker after fork."""
    global _SHARED_DONE, _SHARED_EVASIVE
    _SHARED_DONE = done
    _SHARED_EVASIVE = evasive


def _worker_generate(args):
    """Attack a chunk of samples in a forked worker process.

    Each worker loads its own classifier + agent (avoids CUDA init in the
    parent). Per-sample RNG is seeded deterministically on (base_seed,
    pool_index) so results are reproducible regardless of worker count.

    Returns a list of per-sample result dicts preserving the caller's
    ordering (same as the input chunk).
    """
    (chunk_samples, chunk_pool_indices, chunk_shuffled_positions,
     classifier_name, model_kwargs, agent_name, max_steps, base_seed,
     active_transforms, hard_label) = args

    # Proof-checked jump fixup, same as run_attack_parallel.py. MUST happen here,
    # in the worker, before get_all_transforms()/Classifier.create().
    from evm.proof_fixup import install
    install()

    # Re-import inside worker — keeps the parent process free of CUDA init
    # so fork is safe (same pattern used by adv_evaluate_parallel.py).
    import random as _random
    import numpy as _np
    from classifiers.base import HardLabelClassifier, QueryCountingClassifier
    from classifiers.factory import Classifier
    from transforms.base import get_all_transforms
    from agents.base import create_agent

    clf = Classifier.create(classifier_name, **model_kwargs)
    if hard_label:
        clf = HardLabelClassifier(clf)
    counting_clf = QueryCountingClassifier(clf)

    transforms = get_all_transforms(active=active_transforms)
    agent_kwargs = {}
    if agent_name == "mab":
        agent_kwargs["minimize"] = True
    agent = create_agent(agent_name, transforms=transforms, classifier=clf,
                         max_steps=max_steps, **agent_kwargs)

    results = []
    for i, bc in enumerate(chunk_samples):
        pool_idx = chunk_pool_indices[i]
        shuf_pos = chunk_shuffled_positions[i]

        _random.seed(base_seed + pool_idx)
        _np.random.seed(base_seed + pool_idx)

        counting_clf.reset_count()
        is_mal, _ = counting_clf.predict(bc)
        if not is_mal:
            results.append({
                "shuffled_position": shuf_pos,
                "pool_index": pool_idx,
                "skipped": True,
                "evasive": False,
                "steps": 0,
                "queries": counting_clf.query_count,
                "final_bytecode": None,
                "transforms_applied": [],
            })
            if _SHARED_DONE is not None:
                with _SHARED_DONE.get_lock():
                    _SHARED_DONE.value += 1
            continue

        result = agent.attack_sample(bc, counting_clf, max_steps)
        results.append({
            "shuffled_position": shuf_pos,
            "pool_index": pool_idx,
            "skipped": False,
            "evasive": result["evasive"],
            "steps": result["steps"],
            "queries": counting_clf.query_count,
            "final_bytecode": result.get("final_bytecode") if result["evasive"] else None,
            "transforms_applied": result.get("transforms_applied", []),
        })
        if _SHARED_DONE is not None:
            with _SHARED_DONE.get_lock():
                _SHARED_DONE.value += 1
            if result["evasive"]:
                with _SHARED_EVASIVE.get_lock():
                    _SHARED_EVASIVE.value += 1
    return results


def _parallel_generate_batch(samples, pool_indices, shuffled_positions, *,
                             classifier_name, model_kwargs, agent_name,
                             max_steps, base_seed, active_transforms,
                             hard_label, n_workers, pbar_desc="batch"):
    """Run a single batch in parallel with a live tqdm progress bar.

    Workers bump two shared counters (samples done, evasions found) and the
    main process polls them ~10 Hz to refresh the bar. Returns the per-sample
    results in arbitrary order — the caller should sort by shuffled_position.
    """
    n = len(samples)
    if n == 0:
        return []
    n_workers = min(n_workers, n)

    chunk_size = n // n_workers
    remainder = n % n_workers
    chunks = []
    start = 0
    for w in range(n_workers):
        end = start + chunk_size + (1 if w < remainder else 0)
        chunks.append((
            samples[start:end],
            pool_indices[start:end],
            shuffled_positions[start:end],
            classifier_name, model_kwargs, agent_name, max_steps, base_seed,
            active_transforms, hard_label,
        ))
        start = end

    done = multiprocessing.Value("i", 0)
    evasive = multiprocessing.Value("i", 0)

    all_results = []
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_progress,
        initargs=(done, evasive),
    ) as pool:
        futures = [pool.submit(_worker_generate, chunk) for chunk in chunks]

        with tqdm(total=n, desc=pbar_desc, unit="sample") as pbar:
            last = 0
            while any(not f.done() for f in futures):
                cur = done.value
                if cur > last:
                    pbar.update(cur - last)
                    ev = evasive.value
                    rate = (ev / cur * 100) if cur else 0.0
                    pbar.set_postfix({"evaded": f"{ev}/{cur} ({rate:.1f}%)"})
                    last = cur
                time.sleep(0.1)
            # Final flush after all futures complete.
            cur = done.value
            if cur > last:
                pbar.update(cur - last)

        for fut in futures:
            all_results.extend(fut.result())
    return all_results


def load_and_shuffle_pool(train_malicious_path: Path, seed: int):
    """Load all malicious training samples and return a shuffled pool.

    Returns:
        (all_samples, shuffled_indices, n_total)
    """
    with open(train_malicious_path) as f:
        all_samples = [normalize_hex(line.strip()) for line in f if line.strip()]

    n_total = len(all_samples)
    rng = random.Random(seed)
    shuffled_indices = list(range(n_total))
    rng.shuffle(shuffled_indices)

    return all_samples, shuffled_indices, n_total


def main():
    parser = argparse.ArgumentParser(
        description="Generate adversarial training samples")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()),
                        help="Dataset to use")
    parser.add_argument("--classifier", required=True,
                        help="Classifier to attack (e.g., opcode_histogram)")
    parser.add_argument("--agent", required=True, choices=EVALUATED_AGENTS,
                        help="Agent to generate adversarial examples")
    parser.add_argument("--proportion", type=float, default=0.2,
                        help="Fraction of train_malicious to adversarialize (default: 0.2)")
    parser.add_argument("--max-steps", type=int, default=50,
                        help="Max attack steps per sample (default: 50)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for subset selection (default: 42)")
    parser.add_argument("--hard-label", action="store_true",
                        help="Hard-label attack (no confidence scores)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Custom output directory")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel attack workers (default: 1 = serial). "
                             "MAB is sequential and ignores this.")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Paths
    ds_paths = get_dataset_paths(args.dataset)
    train_mal_path = Path(ds_paths["train_malicious"])
    output_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "data" / "adv-training" / args.dataset / args.classifier)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Select subset
    print(f"\n=== Adversarial Sample Generation ===")
    print(f"Classifier: {args.classifier}, Agent: {args.agent}")
    print(f"Proportion: {args.proportion:.0%}, Max steps: {args.max_steps}\n")

    all_samples, shuffled_indices, n_total_malicious = load_and_shuffle_pool(
        train_mal_path, args.seed)
    n_target = int(n_total_malicious * args.proportion)

    print(f"Target: {n_target} evasive samples from pool of {n_total_malicious}")

    # Step 2: Setup — Config pass for active transforms. Classifier is loaded
    # inside each worker (fork-safe); only needed in parent for hard-label
    # wrapping metadata, which the workers redo locally.
    active = Config.active_transforms()
    c0_model_kwargs = model_kwargs_for(args.classifier, args.dataset)

    # MAB is sequential (Thompson Sampling learns across queries) — force 1 worker.
    n_workers = 1 if args.agent == "mab" else max(1, args.workers)
    if n_workers != args.workers:
        print(f"  [workers] {args.classifier}/{args.agent}: "
              f"using {n_workers} (requested {args.workers})")

    print(f"\nAttacking samples with {args.agent} "
          f"(target: {n_target} evasive, workers: {n_workers})...")
    start_time = time.time()

    # Step 3: Walk the shuffled pool in batches; attack in parallel; take the
    # first n_target evasives in shuffled order. Overshoot within a batch is
    # possible but bounded (batch_size is capped each iteration).
    evasive_in_order = []       # list of result dicts, first n_target evasives
    all_results = []            # every processed sample (for report metrics)
    n_skipped = 0
    n_attempted = 0
    n_evasive_total = 0         # every successful attack, including overshoot

    cursor = 0
    batch_num = 0
    while len(evasive_in_order) < n_target and cursor < n_total_malicious:
        batch_num += 1
        remaining = n_target - len(evasive_in_order)
        # Size the batch: 1.3× remaining target assumes ~77% evasion rate —
        # tight enough to avoid large overshoot, loose enough that a single
        # batch suffices for every classifier we've observed. If evasion
        # drops below 77% a second batch will trigger (a few seconds of
        # overhead, no correctness impact).
        batch_size = min(
            n_total_malicious - cursor,
            max(n_workers * 4, int(remaining * 1.3)),
        )

        batch_pool_indices = shuffled_indices[cursor:cursor + batch_size]
        batch_samples = [all_samples[i] for i in batch_pool_indices]
        batch_positions = list(range(cursor, cursor + batch_size))

        print(f"  Batch {batch_num}: samples [{cursor}:{cursor + batch_size}] "
              f"({batch_size} samples × {n_workers} workers)")

        batch_results = _parallel_generate_batch(
            batch_samples, batch_pool_indices, batch_positions,
            classifier_name=args.classifier, model_kwargs=c0_model_kwargs,
            agent_name=args.agent, max_steps=args.max_steps,
            base_seed=args.seed, active_transforms=active,
            hard_label=args.hard_label, n_workers=n_workers,
            pbar_desc=f"  {args.agent}×{args.classifier} B{batch_num}",
        )
        # Workers return in arbitrary order; sort by shuffled position so
        # the "first n_target evasives in shuffled order" invariant holds.
        batch_results.sort(key=lambda r: r["shuffled_position"])

        for r in batch_results:
            all_results.append(r)
            if r["skipped"]:
                n_skipped += 1
                continue
            n_attempted += 1
            if r["evasive"]:
                n_evasive_total += 1
                if len(evasive_in_order) < n_target:
                    evasive_in_order.append(r)

        cursor += batch_size
        print(f"    → evasive so far: {len(evasive_in_order)}/{n_target} "
              f"(total attempted: {n_attempted}, skipped: {n_skipped})")

    elapsed = time.time() - start_time

    evasive_bytecodes = [r["final_bytecode"] for r in evasive_in_order]
    evasive_source_indices = [r["pool_index"] for r in evasive_in_order]
    n_evasive = len(evasive_bytecodes)
    n_failed = n_attempted - n_evasive_total

    # Re-pack for the existing report schema (field name "transforms" kept
    # for backwards compatibility with downstream readers).
    results = [{
        "pool_index": r["pool_index"],
        "evasive": r["evasive"],
        "steps": r["steps"],
        "queries": r["queries"],
        **({"transforms": r["transforms_applied"]} if r["evasive"] else {}),
    } for r in all_results]

    # Step 5: Save outputs
    evasive_path = output_dir / f"evasive_{args.agent}.txt"
    with open(evasive_path, "w") as f:
        for bc in evasive_bytecodes:
            f.write(bc + "\n")

    # Save source indices for reproducibility
    indices_path = output_dir / f"evasive_{args.agent}_indices.json"
    indices_path.write_text(json.dumps({
        "source_indices": evasive_source_indices,
        "seed": args.seed,
        "proportion": args.proportion,
        "n_target": n_target,
        "n_total_malicious": n_total_malicious,
    }))

    # Save report
    report = {
        "classifier": args.classifier,
        "agent": args.agent,
        "proportion": args.proportion,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "hard_label": args.hard_label,
        "jump_fixup": "proof",
        "front_pad": False,
        "workers": n_workers,
        "n_target": n_target,
        "n_skipped": n_skipped,
        "n_attempted": n_attempted,
        "n_evasive": n_evasive,
        "n_evasive_total": n_evasive_total,
        "n_failed": n_failed,
        "evasion_rate": round(n_evasive_total / n_attempted, 4) if n_attempted > 0 else 0,
        "target_reached": n_evasive >= n_target,
        "total_queries": sum(r.get("queries", 0) for r in results),
        "avg_queries": round(float(np.mean([r["queries"] for r in results])), 1) if results else 0,
        "elapsed_seconds": round(elapsed, 1),
        "evasive_path": str(evasive_path),
    }
    report_path = output_dir / f"generation_{args.agent}.json"
    report_path.write_text(json.dumps(report, indent=2))

    # Summary
    print(f"\n{'='*60}")
    print(f"  GENERATION COMPLETE — {args.agent} vs {args.classifier}")
    print(f"{'='*60}")
    print(f"  Target:    {n_target} evasive ({args.proportion:.0%} of {n_total_malicious})")
    print(f"  Skipped:   {n_skipped} (already misclassified by C₀)")
    print(f"  Attempted: {n_attempted} (correctly classified by C₀)")
    print(f"  Evasive:   {n_evasive} ({'TARGET REACHED' if n_evasive >= n_target else 'POOL EXHAUSTED'})")
    print(f"  Failed:    {n_failed}")
    print(f"  Time:      {elapsed:.1f}s")
    print(f"\n  Files saved to: {output_dir}/")
    print(f"    {evasive_path.name}    — {n_evasive} adversarial bytecodes")
    print(f"    {report_path.name}     — generation report")
    print(f"{'='*60}")

    if n_evasive < n_target:
        print(f"\n  WARNING: Only {n_evasive}/{n_target} evasive samples collected.")
        print(f"  Pool exhausted after {n_attempted} attempts.")

    print(f"\n  Next step:")
    print(f"    python scripts/adv_retrain.py \\")
    print(f"      --classifier {args.classifier} \\")
    print(f"      --adv-dir {output_dir}")


if __name__ == "__main__":
    main()
