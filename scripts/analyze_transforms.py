"""Drive transform_analysis.py over the paper-run layout and aggregate across seeds.

Reuses `per_step_analysis` and `population_analysis` from transform_analysis.py.
Handles MAB minimization explicitly by adding an `essential_rate` (fraction of
minimized-evasive samples in which each transform survived minimization).

Inputs:
    results/<dataset>/<classifier>/run_XXX_<agent>_<feedback>/
        results.json, summary.json

Outputs (results-summaries/):
    transforms_sequential_per_seed.csv       per-seed rows for random/mab
    transforms_population_per_seed.csv       per-seed rows for ga (soft/hard)
    transforms_sequential_agg.csv   mean±std across seeds for sequential
    transforms_population_agg.csv   mean±std across seeds for population
    mab_dominant.csv                RQ2 table: top decisive transform(s)
                                          per (dataset, classifier) for MAB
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

from scripts.transform_analysis import (  # noqa: E402
    per_step_analysis,
    population_analysis,
)

AGENTS = ("random_soft", "mab_soft", "ga_soft", "ga_hard")
SEQUENTIAL = ("random_soft", "mab_soft")
POPULATION = ("ga_soft", "ga_hard")
# Keep in sync with scripts/aggregate.py.
EXPECTED_ATTACK_SET = {
    "phishing1_PhishingHook": 552,
    "phishing2_sizematched": 215,
    "rug_pull": 328,
    "ponzi": 93,
    "honeypots_matched": 75,
}


def parse_agent_key(run_dir_name: str) -> str | None:
    parts = run_dir_name.split("_", 2)
    if len(parts) < 3 or parts[0] != "run":
        return None
    return parts[2] if parts[2] in AGENTS else None


def sample_std(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def essential_stats(results: list[dict]) -> tuple[dict[str, int], int]:
    """For MAB: count per-transform essentials across minimized-evasive samples.

    `transforms_applied` on a minimized sample is the trimmed essential set,
    so a transform is "essential" for that sample if it appears in that list.
    """
    per_tf: dict[str, int] = defaultdict(int)
    n_minimized = 0
    for s in results:
        if not s.get("minimized", False):
            continue
        if not s.get("evasive", False):
            continue
        n_minimized += 1
        for t in set(s["transforms_applied"]):
            per_tf[t] += 1
    return dict(per_tf), n_minimized


def load_run(run_dir: Path) -> tuple[list[dict], dict] | None:
    summary_path = run_dir / "summary.json"
    results_path = run_dir / "results.json"
    if not summary_path.exists() or not results_path.exists():
        print(f"  [skip] missing files: {run_dir}", file=sys.stderr)
        return None
    with summary_path.open() as f:
        summary = json.load(f)
    with results_path.open() as f:
        results = json.load(f)
    return results, summary


def process_sequential(dataset: str, classifier: str, agent_key: str, seed: int,
                       results: list[dict]) -> list[dict]:
    """One row per transform for sequential agents."""
    agent_base = "mab" if agent_key == "mab_soft" else "random"
    stats, totals = per_step_analysis(results, agent_base)
    n_evasive = totals["total_evasive"]
    ess, n_min = ({}, 0)
    if agent_key == "mab_soft":
        ess, n_min = essential_stats(results)

    rows: list[dict] = []
    all_transforms = set(stats.keys()) | set(ess.keys())
    for t in sorted(all_transforms):
        s = stats.get(t, {"applications": 0, "effective": 0, "decisive": 0})
        apps = s["applications"]
        eff = s["effective"]
        dec = s["decisive"]
        rows.append({
            "dataset": dataset,
            "classifier": classifier,
            "agent": agent_key,
            "seed": seed,
            "transform": t,
            "applications": apps,
            "effective": eff,
            "effectiveness_rate": round(eff / apps, 4) if apps > 0 else 0.0,
            "decisive": dec,
            "decisiveness_rate": round(dec / n_evasive, 4) if n_evasive > 0 else 0.0,
            "n_minimized_evasive": n_min,
            "essential_count": ess.get(t, 0),
            "essential_rate": round(ess.get(t, 0) / n_min, 4) if n_min > 0 else 0.0,
            "n_evasive": n_evasive,
            "n_skipped_minimized_non_evasive": totals.get("skipped_minimized", 0),
        })
    return rows


def process_population(dataset: str, classifier: str, agent_key: str, seed: int,
                       results: list[dict]) -> list[dict]:
    stats, totals = population_analysis(results)
    n_samples = totals["n_samples"]
    n_evasive = totals["n_evasive"]
    rows: list[dict] = []
    for t in sorted(stats.keys()):
        s = stats[t]
        rows.append({
            "dataset": dataset,
            "classifier": classifier,
            "agent": agent_key,
            "seed": seed,
            "transform": t,
            "total_uses": s["total_uses"],
            "samples_present": s["samples_present"],
            "presence_rate": round(s["samples_present"] / n_samples, 4)
                if n_samples > 0 else 0.0,
            "evasive_presence": s["samples_evasive_present"],
            "evasive_presence_rate": round(s["samples_evasive_present"] / n_evasive, 4)
                if n_evasive > 0 else 0.0,
            "n_samples": n_samples,
            "n_evasive": n_evasive,
        })
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {path} ({len(rows)} rows)")


def aggregate_seqential(per_seed_rows: list[dict]) -> list[dict]:
    """Mean±std across seeds for sequential rows."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in per_seed_rows:
        groups[(r["dataset"], r["classifier"], r["agent"], r["transform"])].append(r)

    agg: list[dict] = []
    for (ds, clf, ag, tf), rows in groups.items():
        apps = [r["applications"] for r in rows]
        eff_rate = [r["effectiveness_rate"] for r in rows]
        dec_rate = [r["decisiveness_rate"] for r in rows]
        ess_rate = [r["essential_rate"] for r in rows]
        agg.append({
            "dataset": ds,
            "classifier": clf,
            "agent": ag,
            "transform": tf,
            "n_seeds": len(rows),
            "apps_mean": statistics.mean(apps),
            "apps_std": sample_std([float(x) for x in apps]),
            "effectiveness_mean": statistics.mean(eff_rate),
            "effectiveness_std": sample_std(eff_rate),
            "decisiveness_mean": statistics.mean(dec_rate),
            "decisiveness_std": sample_std(dec_rate),
            "essential_mean": statistics.mean(ess_rate),
            "essential_std": sample_std(ess_rate),
        })
    agg.sort(key=lambda r: (
        r["dataset"], r["classifier"], r["agent"], -r["decisiveness_mean"]
    ))
    return agg


def aggregate_population(per_seed_rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in per_seed_rows:
        groups[(r["dataset"], r["classifier"], r["agent"], r["transform"])].append(r)

    agg: list[dict] = []
    for (ds, clf, ag, tf), rows in groups.items():
        uses = [r["total_uses"] for r in rows]
        pres = [r["presence_rate"] for r in rows]
        evas = [r["evasive_presence_rate"] for r in rows]
        agg.append({
            "dataset": ds,
            "classifier": clf,
            "agent": ag,
            "transform": tf,
            "n_seeds": len(rows),
            "uses_mean": statistics.mean(uses),
            "uses_std": sample_std([float(x) for x in uses]),
            "presence_mean": statistics.mean(pres),
            "presence_std": sample_std(pres),
            "evasive_presence_mean": statistics.mean(evas),
            "evasive_presence_std": sample_std(evas),
        })
    agg.sort(key=lambda r: (
        r["dataset"], r["classifier"], r["agent"], -r["evasive_presence_mean"]
    ))
    return agg


def build_mab_dominant(seq_agg: list[dict], top_k: int = 3) -> list[dict]:
    """For MAB, extract the top-k decisive transforms per (dataset, classifier)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in seq_agg:
        if r["agent"] != "mab_soft":
            continue
        groups[(r["dataset"], r["classifier"])].append(r)

    out: list[dict] = []
    for (ds, clf), rows in groups.items():
        # Rank by decisiveness first; fall back to essential_mean for ties / near-zero
        ranked = sorted(
            rows,
            key=lambda r: (
                -r["decisiveness_mean"],
                -r["essential_mean"],
                -r["apps_mean"],
            ),
        )
        for rank, r in enumerate(ranked[:top_k], start=1):
            out.append({
                "dataset": ds,
                "classifier": clf,
                "rank": rank,
                "transform": r["transform"],
                "decisiveness_mean": round(r["decisiveness_mean"], 4),
                "decisiveness_std": round(r["decisiveness_std"], 4),
                "essential_mean": round(r["essential_mean"], 4),
                "essential_std": round(r["essential_std"], 4),
                "effectiveness_mean": round(r["effectiveness_mean"], 4),
                "apps_mean": round(r["apps_mean"], 1),
                "n_seeds": r["n_seeds"],
            })
    out.sort(key=lambda r: (r["dataset"], r["classifier"], r["rank"]))
    return out


def run(root: Path, out_dir: Path) -> None:
    seq_rows: list[dict] = []
    pop_rows: list[dict] = []

    # Same exclusion as aggregate.py: probe datasets are diagnostics attacked
    # with a narrowed (single-classifier) intersection, so their cells are not
    # comparable to grid cells and must not reach a paper table.
    SKIP = {"adv-training", "ponzi_probe", "ponzi_matched"}
    datasets = sorted(p.name for p in root.iterdir()
                      if p.is_dir() and p.name not in SKIP)
    for dataset in datasets:
        for clf_dir in sorted((root / dataset).iterdir()):
            if not clf_dir.is_dir():
                continue
            classifier = clf_dir.name
            for run_dir in sorted(clf_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                agent = parse_agent_key(run_dir.name)
                if agent is None:
                    continue
                loaded = load_run(run_dir)
                if loaded is None:
                    continue
                results, summary = loaded
                seed = summary.get("seed")
                if agent in SEQUENTIAL:
                    seq_rows.extend(process_sequential(
                        dataset, classifier, agent, seed, results
                    ))
                else:
                    pop_rows.extend(process_population(
                        dataset, classifier, agent, seed, results
                    ))

    # Per-seed CSVs
    seq_fields = [
        "dataset", "classifier", "agent", "seed", "transform",
        "applications", "effective", "effectiveness_rate",
        "decisive", "decisiveness_rate",
        "essential_count", "essential_rate", "n_minimized_evasive",
        "n_evasive", "n_skipped_minimized_non_evasive",
    ]
    pop_fields = [
        "dataset", "classifier", "agent", "seed", "transform",
        "total_uses", "samples_present", "presence_rate",
        "evasive_presence", "evasive_presence_rate",
        "n_samples", "n_evasive",
    ]
    write_csv(out_dir / "transforms_sequential_per_seed.csv", seq_rows, seq_fields)
    write_csv(out_dir / "transforms_population_per_seed.csv", pop_rows, pop_fields)

    # Aggregates
    seq_agg = aggregate_seqential(seq_rows)
    pop_agg = aggregate_population(pop_rows)
    seq_agg_fields = [
        "dataset", "classifier", "agent", "transform", "n_seeds",
        "apps_mean", "apps_std",
        "effectiveness_mean", "effectiveness_std",
        "decisiveness_mean", "decisiveness_std",
        "essential_mean", "essential_std",
    ]
    pop_agg_fields = [
        "dataset", "classifier", "agent", "transform", "n_seeds",
        "uses_mean", "uses_std",
        "presence_mean", "presence_std",
        "evasive_presence_mean", "evasive_presence_std",
    ]
    write_csv(out_dir / "transforms_sequential_agg.csv", seq_agg, seq_agg_fields)
    write_csv(out_dir / "transforms_population_agg.csv", pop_agg, pop_agg_fields)

    # MAB dominant
    mab_dom = build_mab_dominant(seq_agg, top_k=3)
    mab_fields = [
        "dataset", "classifier", "rank", "transform",
        "decisiveness_mean", "decisiveness_std",
        "essential_mean", "essential_std",
        "effectiveness_mean", "apps_mean", "n_seeds",
    ]
    write_csv(out_dir / "mab_dominant.csv", mab_dom, mab_fields)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parent.parent
    ap.add_argument(
        "--root",
        type=Path,
        default=repo_root / "results",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results-summaries",
    )
    args = ap.parse_args()
    run(args.root, args.out_dir)


if __name__ == "__main__":
    main()
