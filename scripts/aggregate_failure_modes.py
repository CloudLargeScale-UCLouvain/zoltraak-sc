"""
Aggregate attack failure modes across datasets, classifiers, agents, and seeds.

For each (dataset, classifier, agent, hard_label) combination, counts how
many failures stopped at each budget reason (size / query / other) and
classifies the confidence trajectory (immovable / plateau / decline / near_miss).
If multiple seeds exist (same key), counts are summed and shown per-run average.

Usage:
    python scripts/aggregate_failure_modes.py results
    python scripts/aggregate_failure_modes.py results --csv /tmp/fm.csv
    python scripts/aggregate_failure_modes.py results --only-failures
"""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


CLASSIFIER_SHORT = {
    "gat_cfg": "GAT", "cnn_bytecode": "CNN", "opcode_histogram": "HSC-RF",
    "forta_ngram": "Forta", "gcn_cfg": "GCN", "eca_efficientnet": "ECA",
}


def classify_trajectory(confidence_history):
    """Classify the confidence trajectory of a failed sample."""
    if not confidence_history or len(confidence_history) < 2:
        return "decline"
    init = confidence_history[0]
    final = confidence_history[-1]
    drop_pct = (init - final) / max(init, 0.001)

    if final < 0.6:
        return "near_miss"
    if drop_pct < 0.05:
        return "immovable"
    mid = len(confidence_history) // 2
    if mid > 1 and len(confidence_history) > 3:
        fh = abs(confidence_history[0] - confidence_history[mid])
        sh = abs(confidence_history[mid] - confidence_history[-1])
        if fh > 0.01 and sh < fh * 0.25:
            return "plateau"
    return "decline"


def classify_budget(result, max_steps, query_cap=None):
    """Classify why an attack stopped: size / query / other.

    For sequential agents (Random, MAB), `max_steps` IS the query budget
    (one transform per step = one classifier query). For population agents
    (GA), the query budget is `max_fevals` (separate from chromosome
    length): pass it as `query_cap`.
    """
    budget_pct = result.get("budget_used_pct", 0)
    steps = result.get("steps", 0)
    queries = result.get("queries", 0)
    if budget_pct > 90:
        return "size"
    if query_cap is not None and queries >= query_cap:
        return "query"
    if query_cap is None and steps >= max_steps:
        return "query"
    return "other"


COUNT_FIELDS = (
    "n", "ev", "fail",
    "size", "query", "other",
    "immovable", "plateau", "decline", "near_miss",
)


def _stats(runs, field):
    """(mean, sample-std) of `field` across the per-seed runs of one cell.

    Counts are kept per seed and averaged here as floats (integer division
    would truncate every metric downwards).
    """
    vals = [r[field] for r in runs]
    if not vals:
        return 0.0, 0.0
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) >= 2 else 0.0)


def aggregate(root):
    """
    Walk results tree, aggregate per (dataset, classifier, agent, hard_label).

    Returns a dict keyed by the tuple, mapping to the list of per-seed count
    dicts for that cell (one entry per run).
    """
    # Probe/diagnostic result dirs that must never enter a paper aggregate.
    SKIP_DATASETS = {"adv-training", "ponzi_probe", "ponzi_matched"}
    agg = defaultdict(list)

    for sp in sorted(root.rglob("summary.json")):
        rp = sp.parent / "results.json"
        if not rp.exists():
            continue

        summary = json.loads(sp.read_text())
        results = json.loads(rp.read_text())

        classifier = summary.get("classifier", sp.parent.parent.name)
        agent = summary.get("agent", "?")
        hard_label = summary.get("hard_label", False)
        max_steps = summary.get("max_steps", 30)

        # Population agents: query budget is max_fevals, not max_steps.
        # Defaults match GAAgent defaults.
        query_cap = None
        if agent in ("ga"):
            query_cap = summary.get("ga_max_fevals", summary.get("max_fevals", 500))
        # dataset is assumed to be root/<dataset>/<classifier>/<run>/summary.json
        try:
            dataset = sp.parent.parent.parent.relative_to(root).as_posix()
        except ValueError:
            dataset = sp.parent.parent.parent.name

        # Same exclusion as aggregate.py / analyze_transforms.py /
        # stats/asr_confidence_intervals.py: diagnostic probe datasets are
        # attacked with a narrowed intersection and must not reach a table.
        if dataset in SKIP_DATASETS:
            continue

        key = (dataset, classifier, agent, hard_label)
        run = {f: 0 for f in COUNT_FIELDS}
        run["seed"] = summary.get("seed")

        for r in results:
            run["n"] += 1
            if r.get("evasive"):
                run["ev"] += 1
                continue
            run["fail"] += 1
            run[classify_budget(r, max_steps, query_cap)] += 1
            run[classify_trajectory(r.get("confidence_history", []))] += 1

        agg[key].append(run)

    return agg


def print_table(agg, only_failures=False):
    """Print a human-readable summary table."""
    header = (
        f"{'Dataset':<24s} {'Clf':<7s} {'Agent':<7s} {'HL':<3s} | "
        f"{'ASR':>5s} {'Fail':>5s} │ "
        f"{'Size':>5s} {'Query':>5s} {'Other':>5s} │ "
        f"{'Immov':>5s} {'Plat':>5s} {'Decl':>5s} {'Near':>5s} │ "
        f"{'seeds':>5s}"
    )
    print(header)
    print("-" * len(header))

    for key in sorted(agg.keys()):
        dataset, classifier, agent, hard_label = key
        runs = agg[key]
        if not runs:
            continue

        # per-seed means (kept as floats; no truncation)
        n, _ = _stats(runs, "n")
        ev, _ = _stats(runs, "ev")
        fail, _ = _stats(runs, "fail")
        if only_failures and fail == 0:
            continue

        asr = ev / n * 100 if n > 0 else 0.0
        size, _ = _stats(runs, "size")
        query, _ = _stats(runs, "query")
        other, _ = _stats(runs, "other")
        imm, _ = _stats(runs, "immovable")
        plat, _ = _stats(runs, "plateau")
        decl, _ = _stats(runs, "decline")
        near, _ = _stats(runs, "near_miss")

        clf = CLASSIFIER_SHORT.get(classifier, classifier)
        hl = "H" if hard_label else "S"

        print(f"{dataset:<24s} {clf:<7s} {agent:<7s} {hl:<3s} | "
              f"{asr:>4.0f}% {fail:>5.1f} │ "
              f"{size:>5.1f} {query:>5.1f} {other:>5.1f} │ "
              f"{imm:>5.1f} {plat:>5.1f} {decl:>5.1f} {near:>5.1f} │ "
              f"{len(runs):>5d}")


CSV_FIELDS = (
    ("fail",       "fail"),
    ("size",       "size_limited"),
    ("query",      "query_limited"),
    ("other",      "other_limited"),
    ("immovable",  "immovable"),
    ("plateau",    "plateau"),
    ("decline",    "decline"),
    ("near_miss",  "near_miss"),
)


def write_csv(agg, csv_path):
    """Write per-seed mean/std counts to CSV for downstream processing."""
    header = [
        "dataset", "classifier", "agent", "hard_label", "seeds",
        "n_samples", "n_evasions", "asr",
    ]
    for _, name in CSV_FIELDS:
        header += [name, f"{name}_std"]

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for key in sorted(agg.keys()):
            dataset, classifier, agent, hard_label = key
            runs = agg[key]
            if not runs:
                continue
            n, _ = _stats(runs, "n")
            ev, _ = _stats(runs, "ev")
            asr = ev / n if n > 0 else 0.0
            row = [
                dataset, classifier, agent, int(hard_label), len(runs),
                round(n, 4), round(ev, 4), round(asr, 4),
            ]
            for field, _ in CSV_FIELDS:
                m, s = _stats(runs, field)
                row += [round(m, 4), round(s, 4)]
            w.writerow(row)


def write_per_seed_csv(agg, csv_path):
    """Write one row per (cell, seed) with raw counts.

    Percentages that pool several cells (Appendix E) must be formed per seed
    and only then averaged; a mean/std aggregate cannot be re-pooled correctly,
    so the per-seed counts are emitted alongside it.
    """
    header = [
        "dataset", "classifier", "agent", "hard_label", "seed",
        "n_samples", "n_evasions",
    ] + [name for _, name in CSV_FIELDS]

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for key in sorted(agg.keys()):
            dataset, classifier, agent, hard_label = key
            for run in sorted(agg[key], key=lambda r: (r["seed"] is None, r["seed"])):
                w.writerow([
                    dataset, classifier, agent, int(hard_label), run["seed"],
                    run["n"], run["ev"],
                ] + [run[field] for field, _ in CSV_FIELDS])


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate failure modes across runs (averaged over seeds)"
    )
    parser.add_argument("results_dir", type=str,
                        help="Root directory containing dataset/classifier/run_* subfolders")
    parser.add_argument("--csv", type=str, default=None,
                        help="Write per-seed mean/std counts to CSV")
    parser.add_argument("--csv-per-seed", type=str, default=None,
                        help="Write raw per-(cell, seed) counts to CSV")
    parser.add_argument("--only-failures", action="store_true",
                        help="Hide rows where all attacks succeeded")
    args = parser.parse_args()

    root = Path(args.results_dir)
    if not root.is_dir():
        print(f"Error: {root} is not a directory", file=sys.stderr)
        return 1

    agg = aggregate(root)
    if not agg:
        print(f"No runs found under {root}", file=sys.stderr)
        return 1

    print_table(agg, only_failures=args.only_failures)

    if args.csv:
        write_csv(agg, args.csv)
        print(f"\nCSV written to {args.csv}")

    if args.csv_per_seed:
        write_per_seed_csv(agg, args.csv_per_seed)
        print(f"Per-seed CSV written to {args.csv_per_seed}")

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
