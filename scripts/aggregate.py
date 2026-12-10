"""Aggregate paper-run results into per-seed and per-cell CSVs.

Inputs:  results/<dataset>/<classifier>/run_XXX_<agent>_<feedback>/
         - summary.json (required)
         - results.json (optional; used for medians)

Outputs:
  results-summaries/asr_per_seed.csv      -- one row per (dataset, classifier, agent, seed)
  results-summaries/asr_agg.csv  -- one row per (dataset, classifier, agent)

Agent keys are parsed from the run-dir suffix and are one of:
  random_soft, mab_soft, ga_soft, ga_hard.
Seed is read from summary.json (not from run_XXX index).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

AGENTS = ("random_soft", "mab_soft", "ga_soft", "ga_hard")
# Size of the attack set per task: malicious test contracts that all six
# classifiers label correctly.
EXPECTED_ATTACK_SET = {
    "phishing1_PhishingHook": 552,
    "phishing2_sizematched": 215,
    "rug_pull": 328,
    "ponzi": 93,
    "honeypots_matched": 75,
}
EXPECTED_SEEDS = 3  # 42, 43, 44


def parse_agent_key(run_dir_name: str) -> str | None:
    """run_XXX_<agent>_<feedback> -> 'agent_feedback' (e.g. 'random_soft')."""
    parts = run_dir_name.split("_", 2)
    if len(parts) < 3 or parts[0] != "run":
        return None
    suffix = parts[2]
    return suffix if suffix in AGENTS else None


def median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def sample_std(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def process_run(run_dir: Path) -> dict | None:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        print(f"  [skip] no summary.json: {run_dir}", file=sys.stderr)
        return None
    with summary_path.open() as f:
        summary = json.load(f)

    results_path = run_dir / "results.json"
    per_sample: list[dict] = []
    if results_path.exists():
        try:
            with results_path.open() as f:
                per_sample = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  [warn] bad results.json in {run_dir}: {e}", file=sys.stderr)

    queries = [r["queries"] for r in per_sample if "queries" in r]
    bytes_added = [r["bytes_added"] for r in per_sample if "bytes_added" in r]

    transform_usage = summary.get("transform_usage", {}) or {}
    total_usage = sum(transform_usage.values()) or 1
    if transform_usage:
        top_name, top_count = max(transform_usage.items(), key=lambda kv: kv[1])
        top_pct = 100.0 * top_count / total_usage
    else:
        top_name, top_pct = "", 0.0

    return {
        "asr": summary.get("evasion_rate"),
        "n_samples": summary.get("n_samples"),
        "n_evasive": summary.get("n_evasions"),
        "avg_queries": summary.get("avg_queries"),
        "avg_bloat_bytes": summary.get("avg_bytes_added"),
        "median_queries": median(queries),
        "median_bloat_bytes": median(bytes_added),
        "top_transform": top_name,
        "top_transform_pct": round(top_pct, 2),
        "seed": summary.get("seed"),
        "hard_label": summary.get("hard_label"),
        "dataset": summary.get("dataset"),
        "classifier": summary.get("classifier"),
        "agent_summary": summary.get("agent"),  # kept for cross-check only
    }


def aggregate(root: Path, out_per_seed: Path, out_agg: Path) -> None:
    if not root.is_dir():
        sys.exit(f"results root not found: {root}")

    # Probe datasets are diagnostics, not RQ1 cells: they are attacked with a
    # narrowed intersection (one classifier, not the 6-way set) so their ASR is
    # not comparable to a grid cell. Excluded here rather than filtered
    # downstream, so they can never leak into a table by omission.
    SKIP = {"adv-training", "ponzi_probe", "ponzi_matched"}
    datasets = sorted(p.name for p in root.iterdir()
                      if p.is_dir() and p.name not in SKIP)
    skipped = sorted(p.name for p in root.iterdir()
                     if p.is_dir() and p.name in SKIP and p.name != "adv-training")
    print(f"Found {len(datasets)} dataset dirs: {datasets}")
    if skipped:
        print(f"Skipped probe dirs (not RQ1): {skipped}")

    per_seed_rows: list[dict] = []
    # Agents that appear anywhere in the tree: the per-cell seed count is
    # printed for these only, so a missing run of an agent that was run
    # elsewhere shows up.
    present = {parse_agent_key(r.name) for r in root.glob("*/*/run_*")} - {None}
    # (dataset, classifier, agent) -> list of per-seed row dicts
    cells: dict[tuple[str, str, str], list[dict]] = defaultdict(list)

    for dataset in datasets:
        dset_dir = root / dataset
        expected_n = EXPECTED_ATTACK_SET.get(dataset)
        classifiers = sorted(p.name for p in dset_dir.iterdir() if p.is_dir())
        for classifier in classifiers:
            clf_dir = dset_dir / classifier
            run_dirs = sorted(p for p in clf_dir.iterdir() if p.is_dir())
            agent_count: dict[str, int] = defaultdict(int)
            for run_dir in run_dirs:
                agent = parse_agent_key(run_dir.name)
                if agent is None:
                    print(
                        f"  [skip] unparseable run dir: {run_dir}", file=sys.stderr
                    )
                    continue
                row = process_run(run_dir)
                if row is None:
                    continue

                # Sanity: n_samples must match the dataset's attack-set size.
                if (
                    expected_n is not None
                    and row["n_samples"] is not None
                    and row["n_samples"] != expected_n
                ):
                    print(
                        f"  [warn] {dataset}/{classifier}/{run_dir.name}: "
                        f"n_samples={row['n_samples']} (expected {expected_n})",
                        file=sys.stderr,
                    )

                full_row = {
                    "dataset": dataset,
                    "classifier": classifier,
                    "agent": agent,
                    "seed": row["seed"],
                    "asr": row["asr"],
                    "n_samples": row["n_samples"],
                    "n_evasive": row["n_evasive"],
                    "avg_queries": row["avg_queries"],
                    "avg_bloat_bytes": row["avg_bloat_bytes"],
                    "median_queries": row["median_queries"],
                    "median_bloat_bytes": row["median_bloat_bytes"],
                    "top_transform": row["top_transform"],
                    "top_transform_pct": row["top_transform_pct"],
                    "run_dir": str(run_dir.relative_to(root)),
                }
                per_seed_rows.append(full_row)
                cells[(dataset, classifier, agent)].append(full_row)
                agent_count[agent] += 1

            # Per-cell summary line with seed count
            for agent in AGENTS:
                if agent not in present:
                    continue
                n = agent_count.get(agent, 0)
                flag = "" if n == EXPECTED_SEEDS else f" [!= {EXPECTED_SEEDS}]"
                print(f"  {dataset}/{classifier}/{agent}: {n} seeds{flag}")

    # ---- per-seed CSV ----
    per_seed_cols = [
        "dataset", "classifier", "agent", "seed",
        "asr", "n_samples", "n_evasive",
        "avg_queries", "avg_bloat_bytes",
        "median_queries", "median_bloat_bytes",
        "top_transform", "top_transform_pct",
        "run_dir",
    ]
    per_seed_rows.sort(
        key=lambda r: (
            r["dataset"], r["classifier"], r["agent"], r["seed"] or 0
        )
    )
    out_per_seed.parent.mkdir(parents=True, exist_ok=True)
    with out_per_seed.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_seed_cols)
        w.writeheader()
        for r in per_seed_rows:
            w.writerow({k: r.get(k) for k in per_seed_cols})
    print(f"\nWrote {out_per_seed} ({len(per_seed_rows)} rows)")

    # ---- aggregate (per-cell, mean+/-std across seeds) CSV ----
    agg_cols = [
        "dataset", "classifier", "agent", "n_seeds",
        "asr_mean", "asr_std", "asr_min", "asr_max",
        "queries_mean", "queries_std",
        "bloat_mean", "bloat_std",
    ]
    agg_rows: list[dict] = []
    for (dataset, classifier, agent), rows in cells.items():
        asrs = [r["asr"] for r in rows if r["asr"] is not None]
        qs = [r["avg_queries"] for r in rows if r["avg_queries"] is not None]
        bs = [r["avg_bloat_bytes"] for r in rows if r["avg_bloat_bytes"] is not None]
        if not asrs:
            continue
        agg_rows.append({
            "dataset": dataset,
            "classifier": classifier,
            "agent": agent,
            "n_seeds": len(rows),
            "asr_mean": statistics.mean(asrs),
            "asr_std": sample_std(asrs),
            "asr_min": min(asrs),
            "asr_max": max(asrs),
            "queries_mean": statistics.mean(qs) if qs else None,
            "queries_std": sample_std(qs) if qs else 0.0,
            "bloat_mean": statistics.mean(bs) if bs else None,
            "bloat_std": sample_std(bs) if bs else 0.0,
        })
    agg_rows.sort(key=lambda r: (r["dataset"], r["classifier"], r["agent"]))
    with out_agg.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        for r in agg_rows:
            w.writerow({k: r.get(k) for k in agg_cols})
    print(f"Wrote {out_agg} ({len(agg_rows)} cells)")

    # Flag short/long cells
    short = [r for r in agg_rows if r["n_seeds"] != EXPECTED_SEEDS]
    if short:
        print(f"\n{len(short)} cells with != {EXPECTED_SEEDS} seeds:")
        for r in short:
            key = (r["dataset"], r["classifier"], r["agent"])
            seeds = sorted(x["seed"] for x in cells[key])
            print(
                f"  {r['dataset']}/{r['classifier']}/{r['agent']}: "
                f"n_seeds={r['n_seeds']} seeds={seeds}"
            )
    else:
        print(f"\nAll {len(agg_rows)} cells have {EXPECTED_SEEDS} seeds.")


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
        default=repo_root / "results-summaries" / "asr_per_seed.csv",
    )
    ap.add_argument(
        "--out-agg",
        type=Path,
        default=repo_root / "results-summaries" / "asr_agg.csv",
    )
    args = ap.parse_args()
    aggregate(args.root, args.out_per_seed, args.out_agg)


if __name__ == "__main__":
    main()
