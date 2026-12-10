"""Compute the cross-classifier transferability matrices of the main grid.

Scope:
  5 datasets x agents (default mab_soft, ga_soft;
  any of the four run suffixes via --agents) x 3 seeds x 6 sources x 5 targets.
  With mab_soft and ga_soft only: 900 per-cell evaluations, 10 mean-std matrices.

For each (dataset, agent, seed, source), reads
  results/<dataset>/<source>/run_XXX_<agent>/evasive_bytecodes.txt
and evaluates each sample against every other target classifier, loading
target checkpoints from models/<dataset>/<target>/ via
`Classifier.create_from_dir` (per-dataset models).

Outputs:
  results-summaries/transferability_per_seed.csv     -- per (dataset, agent,
                                                            seed, source, target)
  results-summaries/transferability_agg.csv -- per (dataset, agent,
                                                            source, target),
                                                            mean/std over seeds

Target models are cached (name, dataset) and reused across sources and
seeds: 6 classifiers x 5 datasets = 30 model loads for the whole run.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifiers.factory import Classifier  # noqa: E402
from evm.disassembler import normalize_hex  # noqa: E402

AGENTS = ("mab_soft", "ga_soft")   # default --agents
# Every run suffix --agents may name.
ALL_AGENTS = ("random_soft", "mab_soft", "ga_soft", "ga_hard")
SEEDS = (42, 43, 44)
CLASSIFIERS = (
    "opcode_histogram", "forta_ngram", "cnn_bytecode",
    "eca_efficientnet", "gcn_cfg", "gat_cfg",
)
DATASETS = (
    "phishing1",
    "phishing2",
    "rug_pull",
    "ponzi",
    "honeypots",
)


def parse_agent_key(run_dir_name: str) -> str | None:
    parts = run_dir_name.split("_", 2)
    if len(parts) < 3 or parts[0] != "run":
        return None
    return parts[2] if parts[2] in ALL_AGENTS else None


def find_run_dir(clf_dir: Path, agent: str, target_seed: int) -> Path | None:
    """Return the run directory for (agent, seed) under a classifier dir."""
    if not clf_dir.is_dir():
        return None
    for run_dir in sorted(clf_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        if parse_agent_key(run_dir.name) != agent:
            continue
        summary_p = run_dir / "summary.json"
        if not summary_p.exists():
            continue
        with summary_p.open() as f:
            seed = json.load(f).get("seed")
        if seed == target_seed:
            return run_dir
    return None


def load_bytecodes(path: Path) -> list[str]:
    with path.open() as f:
        return [normalize_hex(line.strip()) for line in f if line.strip()]


def load_target_classifier(name: str, dataset: str, models_root: Path):
    model_dir = models_root / dataset / name
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"No model dir for {name} on {dataset}: {model_dir}"
        )
    return Classifier.create_from_dir(name, str(model_dir))


def sample_std(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def compute(
    results_root: Path,
    models_root: Path,
    datasets: tuple,
    agents: tuple,
    seeds: tuple,
    limit_per_run: int | None,
) -> list[dict]:
    rows: list[dict] = []
    # Cache: (classifier_name, dataset) -> BaseClassifier
    clf_cache: dict[tuple[str, str], object] = {}

    for dataset in datasets:
        dset_dir = results_root / dataset
        if not dset_dir.is_dir():
            print(f"  [skip] no results for {dataset}", file=sys.stderr)
            continue

        # Ensure all 6 target classifiers exist for this dataset before we
        # start — fail fast if a model is missing.
        for name in CLASSIFIERS:
            if (name, dataset) not in clf_cache:
                print(f"  loading {name} on {dataset}...", flush=True)
                t0 = time.time()
                clf_cache[(name, dataset)] = load_target_classifier(
                    name, dataset, models_root
                )
                print(f"    loaded in {time.time() - t0:.1f}s", flush=True)

        for agent in agents:
            for seed in seeds:
                for source in CLASSIFIERS:
                    src_clf_dir = dset_dir / source
                    run_dir = find_run_dir(src_clf_dir, agent, seed)
                    if run_dir is None:
                        print(
                            f"  [skip] missing run: {dataset}/{source}/"
                            f"{agent}/seed={seed}",
                            file=sys.stderr,
                        )
                        continue
                    ev_path = run_dir / "evasive_bytecodes.txt"
                    if not ev_path.exists():
                        print(f"  [skip] no evasive_bytecodes.txt in {run_dir}",
                              file=sys.stderr)
                        continue
                    bytecodes = load_bytecodes(ev_path)
                    if limit_per_run is not None:
                        bytecodes = bytecodes[:limit_per_run]
                    n_src = len(bytecodes)
                    if n_src == 0:
                        continue

                    for target in CLASSIFIERS:
                        if target == source:
                            continue
                        tgt_clf = clf_cache[(target, dataset)]
                        t0 = time.time()
                        n_evaded = 0
                        for bc in bytecodes:
                            is_mal, _ = tgt_clf.predict(bc)
                            if not is_mal:
                                n_evaded += 1
                        elapsed = time.time() - t0
                        rate = n_evaded / n_src
                        rows.append({
                            "dataset":          dataset,
                            "agent":            agent,
                            "seed":             seed,
                            "source":           source,
                            "target":           target,
                            "n_source_evasive": n_src,
                            "n_target_evaded":  n_evaded,
                            "transfer_rate":    rate,
                            "elapsed_seconds":  round(elapsed, 2),
                        })
                        print(
                            f"  {dataset}/{agent}/seed={seed}  {source:>17s} "
                            f"-> {target:<17s}  {n_evaded:>4d}/{n_src:<4d}  "
                            f"({rate:.1%})  [{elapsed:.1f}s]",
                            flush=True,
                        )

    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["agent"], r["source"], r["target"])
        groups[key].append(r)

    agg: list[dict] = []
    for (dataset, agent, source, target), rs in groups.items():
        rates = [r["transfer_rate"] for r in rs]
        n_src = [r["n_source_evasive"] for r in rs]
        agg.append({
            "dataset":          dataset,
            "agent":            agent,
            "source":           source,
            "target":           target,
            "n_seeds":          len(rs),
            "rate_mean":        statistics.mean(rates),
            "rate_std":         sample_std(rates),
            "rate_min":         min(rates),
            "rate_max":         max(rates),
            "n_source_mean":    statistics.mean(n_src),
            "n_source_min":     min(n_src),
            "n_source_max":     max(n_src),
        })
    agg.sort(key=lambda r: (r["dataset"], r["agent"], r["source"], r["target"]))
    return agg


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {path} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parent.parent
    ap.add_argument(
        "--results-root",
        type=Path,
        default=repo_root / "results",
    )
    ap.add_argument(
        "--models-root",
        type=Path,
        default=repo_root / "models",
    )
    ap.add_argument(
        "--out-per-seed",
        type=Path,
        default=repo_root / "results-summaries" / "transferability_per_seed.csv",
    )
    ap.add_argument(
        "--out-agg",
        type=Path,
        default=repo_root / "results-summaries" / "transferability_agg.csv",
    )
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents",   nargs="+", default=list(AGENTS), choices=ALL_AGENTS)
    ap.add_argument("--seeds",    nargs="+", type=int, default=list(SEEDS))
    ap.add_argument(
        "--limit-per-run",
        type=int,
        default=None,
        help="Cap evasive samples per source run (for smoke testing).",
    )
    args = ap.parse_args()

    rows = compute(
        results_root   = args.results_root,
        models_root    = args.models_root,
        datasets       = tuple(args.datasets),
        agents         = tuple(args.agents),
        seeds          = tuple(args.seeds),
        limit_per_run  = args.limit_per_run,
    )

    per_seed_fields = [
        "dataset", "agent", "seed", "source", "target",
        "n_source_evasive", "n_target_evaded",
        "transfer_rate", "elapsed_seconds",
    ]
    agg_fields = [
        "dataset", "agent", "source", "target", "n_seeds",
        "rate_mean", "rate_std", "rate_min", "rate_max",
        "n_source_mean", "n_source_min", "n_source_max",
    ]
    write_csv(args.out_per_seed, rows, per_seed_fields)
    write_csv(args.out_agg, aggregate(rows), agg_fields)


if __name__ == "__main__":
    main()
