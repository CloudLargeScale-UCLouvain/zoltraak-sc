"""Aggregate main-grid gas-delta statistics (final_gas - original_gas) into CSVs.

Gas delta is computed per evasive sample as `final_gas - original_gas`
(stored as `gas_added` in results.json). Non-evasive samples are excluded
because they have no "final" bytecode — they exhausted budget without
evading.

Outputs:
  results-summaries/gas_per_seed.csv     one row per (dataset, classifier,
                                            agent, seed); columns: mean, median,
                                            min, max, n_evasive, run_dir.
  results-summaries/gas_agg.csv one row per (dataset, classifier,
                                            agent); mean/std/min/max across
                                            3 seeds of the seed-level mean,
                                            plus mean/std of seed-level medians.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

AGENTS = ("random_soft", "mab_soft", "ga_soft", "ga_hard")


def parse_agent_key(run_dir_name: str) -> str | None:
    parts = run_dir_name.split("_", 2)
    if len(parts) < 3 or parts[0] != "run":
        return None
    return parts[2] if parts[2] in AGENTS else None


def sample_std(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def process_run(run_dir: Path) -> dict | None:
    summary_p = run_dir / "summary.json"
    results_p = run_dir / "results.json"
    if not summary_p.exists() or not results_p.exists():
        print(f"  [skip] missing files: {run_dir}", file=sys.stderr)
        return None
    with summary_p.open() as f:
        summary = json.load(f)
    with results_p.open() as f:
        results = json.load(f)

    # Gas delta: only for evasive samples with a valid gas_added field.
    deltas = [
        r["gas_added"] for r in results
        if r.get("evasive") and "gas_added" in r
    ]
    if not deltas:
        return {
            "dataset": summary.get("dataset"),
            "classifier": summary.get("classifier"),
            "seed": summary.get("seed"),
            "n_evasive": 0,
            "gas_mean": None,
            "gas_median": None,
            "gas_min": None,
            "gas_max": None,
        }
    return {
        "dataset": summary.get("dataset"),
        "classifier": summary.get("classifier"),
        "seed": summary.get("seed"),
        "n_evasive": len(deltas),
        "gas_mean": statistics.mean(deltas),
        "gas_median": statistics.median(deltas),
        "gas_min": min(deltas),
        "gas_max": max(deltas),
    }


def aggregate(root: Path, out_per_seed: Path, out_agg: Path) -> None:
    per_seed_rows: list[dict] = []
    cells: dict[tuple[str, str, str], list[dict]] = defaultdict(list)

    for dataset_dir in sorted(p for p in root.iterdir()
                              if p.is_dir() and p.name != "adv-training"):
        for clf_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            for run_dir in sorted(p for p in clf_dir.iterdir() if p.is_dir()):
                agent = parse_agent_key(run_dir.name)
                if agent is None:
                    continue
                row = process_run(run_dir)
                if row is None:
                    continue
                full = {
                    "dataset":      row["dataset"],
                    "classifier":   row["classifier"],
                    "agent":        agent,
                    "seed":         row["seed"],
                    "n_evasive":    row["n_evasive"],
                    "gas_mean":     row["gas_mean"],
                    "gas_median":   row["gas_median"],
                    "gas_min":      row["gas_min"],
                    "gas_max":      row["gas_max"],
                    "run_dir":      str(run_dir.relative_to(root)),
                }
                per_seed_rows.append(full)
                cells[(row["dataset"], row["classifier"], agent)].append(full)

    per_seed_cols = [
        "dataset", "classifier", "agent", "seed",
        "n_evasive", "gas_mean", "gas_median", "gas_min", "gas_max",
        "run_dir",
    ]
    per_seed_rows.sort(key=lambda r: (r["dataset"], r["classifier"], r["agent"], r["seed"] or 0))
    out_per_seed.parent.mkdir(parents=True, exist_ok=True)
    with out_per_seed.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_seed_cols)
        w.writeheader()
        for r in per_seed_rows:
            w.writerow({k: r.get(k) for k in per_seed_cols})
    print(f"Wrote {out_per_seed} ({len(per_seed_rows)} rows)")

    agg_cols = [
        "dataset", "classifier", "agent", "n_seeds",
        "gas_mean",   "gas_mean_std",
        "gas_median", "gas_median_std",
        "gas_min",    "gas_max",
    ]
    agg_rows: list[dict] = []
    for (dataset, classifier, agent), rows in cells.items():
        means   = [r["gas_mean"]   for r in rows if r["gas_mean"]   is not None]
        medians = [r["gas_median"] for r in rows if r["gas_median"] is not None]
        mins    = [r["gas_min"]    for r in rows if r["gas_min"]    is not None]
        maxs    = [r["gas_max"]    for r in rows if r["gas_max"]    is not None]
        if not means:
            continue
        agg_rows.append({
            "dataset":         dataset,
            "classifier":      classifier,
            "agent":           agent,
            "n_seeds":         len(rows),
            "gas_mean":        statistics.mean(means),
            "gas_mean_std":    sample_std(means),
            "gas_median":      statistics.mean(medians) if medians else None,
            "gas_median_std":  sample_std(medians) if medians else 0.0,
            "gas_min":         min(mins),
            "gas_max":         max(maxs),
        })
    agg_rows.sort(key=lambda r: (r["dataset"], r["classifier"], r["agent"]))
    with out_agg.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        for r in agg_rows:
            w.writerow({k: r.get(k) for k in agg_cols})
    print(f"Wrote {out_agg} ({len(agg_rows)} cells)")

    short = [r for r in agg_rows if r["n_seeds"] != 3]
    if short:
        print(f"\n{len(short)} cells with != 3 seeds:")
        for r in short:
            print(f"  {r['dataset']}/{r['classifier']}/{r['agent']}: n_seeds={r['n_seeds']}")
    else:
        print(f"\nAll {len(agg_rows)} cells have 3 seeds.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parent.parent
    ap.add_argument(
        "--root",
        type=Path,
        default=repo_root / "results",
    )
    ap.add_argument(
        "--out-per-seed",
        type=Path,
        default=repo_root / "results-summaries" / "gas_per_seed.csv",
    )
    ap.add_argument(
        "--out-agg",
        type=Path,
        default=repo_root / "results-summaries" / "gas_agg.csv",
    )
    args = ap.parse_args()
    aggregate(args.root, args.out_per_seed, args.out_agg)


if __name__ == "__main__":
    main()