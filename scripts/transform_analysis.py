"""
Transform effectiveness and decisiveness analysis for Zoltraak-sc.

Metrics:
  - Effectiveness rate: fraction of transform applications that reduce classifier
    confidence (only computable for sequential agents: random, mab).
  - Decisiveness rate: fraction of successful evasions where a transform caused
    the final label flip (confidence crossing 0.5 threshold).
  - Usage frequency: how often each transform appears across all samples.
  - Essential rate (MAB only): fraction of minimized samples where transform
    survived minimization (i.e., was essential for evasion).

Limitations:
  - Population-based agents (ga) apply all transforms at once per candidate. Per-transform effectiveness cannot be computed — only usage
    frequency and overall presence are reported.
  - MAB minimized samples have post-minimization transforms_applied but
    original confidence_history. Per-step analysis uses only non-minimized
    samples; essential rate uses only minimized samples.

Usage:
    python scripts/transform_analysis.py report results/<classifier>/run_v5/run_005/results.json
    python scripts/transform_analysis.py batch --results-dir results/
    python scripts/transform_analysis.py batch --results-dir results/ --csv output.csv

See Docs/analysis_tutorial.md for full tutorial.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

EVASION_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_run(path: str) -> Tuple[List[Dict], Dict]:
    """Load results.json and companion summary.json."""
    with open(path) as f:
        results = json.load(f)
    summary_path = Path(path).parent / "summary.json"
    summary = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
    return results, summary


def is_sequential_agent(agent: str) -> bool:
    """Sequential agents apply one transform per step."""
    return agent in ("random", "mab")


def is_population_agent(agent: str) -> bool:
    """Population agents apply all transforms at once per step."""
    return agent == "ga"


# ---------------------------------------------------------------------------
# Per-step analysis (sequential agents only)
# ---------------------------------------------------------------------------

def per_step_analysis(
    results: List[Dict], agent: str
) -> Tuple[Dict[str, Dict], Dict[str, int]]:
    """Compute per-transform effectiveness for sequential agents.

    Returns:
        transform_stats: {transform: {applications, effective, decisive}}
        totals: {total_applications, total_effective, total_evasive, total_decisive}

    MAB minimized samples are skipped entirely — transforms_applied is
    post-minimization but confidence_history is from the original run,
    so they don't align. The minimized set itself already indicates
    which transforms are essential.
    """
    stats: Dict[str, Dict] = defaultdict(lambda: {
        "applications": 0,
        "effective": 0,      # reduced confidence
        "decisive": 0,       # caused the evasion flip
    })
    totals = {
        "total_applications": 0,
        "total_effective": 0,
        "total_evasive": 0,
        "total_decisive": 0,
        "skipped_minimized": 0,
    }

    for sample in results:
        transforms = list(sample["transforms_applied"])
        conf = sample["confidence_history"]
        evasive = sample["evasive"]
        minimized = sample.get("minimized", False)

        # Skip minimized MAB samples — alignment is broken.
        if minimized:
            totals["skipped_minimized"] += 1
            if evasive:
                totals["total_evasive"] += 1
            continue

        # Verify alignment: len(transforms) + 1 == len(conf)
        if len(transforms) + 1 != len(conf):
            continue

        if evasive:
            totals["total_evasive"] += 1

        for i, t_name in enumerate(transforms):
            conf_before = conf[i]
            conf_after = conf[i + 1]
            stats[t_name]["applications"] += 1
            totals["total_applications"] += 1

            if conf_after < conf_before:
                stats[t_name]["effective"] += 1
                totals["total_effective"] += 1

            # Decisive: this step crossed the evasion threshold
            if evasive and conf_before >= EVASION_THRESHOLD and conf_after < EVASION_THRESHOLD:
                stats[t_name]["decisive"] += 1
                totals["total_decisive"] += 1

    return dict(stats), totals


# ---------------------------------------------------------------------------
# Population agent analysis (usage frequency only)
# ---------------------------------------------------------------------------

def population_analysis(
    results: List[Dict],
) -> Tuple[Dict[str, Dict], Dict]:
    """For population agents, compute usage frequency and presence rate.

    Returns:
        stats: {transform: {total_uses, samples_present, samples_evasive_present}}
        totals: {n_samples, n_evasive}
    """
    stats: Dict[str, Dict] = defaultdict(lambda: {
        "total_uses": 0,
        "samples_present": 0,
        "samples_evasive_present": 0,
    })
    n_samples = len(results)
    n_evasive = sum(1 for s in results if s["evasive"])

    for sample in results:
        transforms = list(sample["transforms_applied"])
        present = set(transforms)
        counts = Counter(transforms)
        evasive = sample["evasive"]

        for t_name, cnt in counts.items():
            stats[t_name]["total_uses"] += cnt
            stats[t_name]["samples_present"] += 1
            if evasive:
                stats[t_name]["samples_evasive_present"] += 1

    return dict(stats), {"n_samples": n_samples, "n_evasive": n_evasive}


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def print_sequential_report(
    agent: str, classifier: str,
    stats: Dict[str, Dict], totals: Dict,
):
    """Print effectiveness/decisiveness table for sequential agents."""
    print(f"\n{'='*80}")
    print(f"  Transform Analysis — {agent} × {classifier}")
    print(f"  Type: sequential (per-step analysis)")
    print(f"{'='*80}")

    n_evasive = totals["total_evasive"]
    skipped = totals.get("skipped_minimized", 0)
    if skipped:
        print(f"  Note: {skipped} minimized samples skipped (MAB post-minimization)")

    print(f"\n  {'Transform':<22} {'Apps':>6} {'Effect':>6} {'Eff%':>7} "
          f"{'Decis':>6} {'Dec%':>7}")
    print(f"  {'-'*62}")

    # Sort by applications descending
    sorted_transforms = sorted(stats.keys(), key=lambda t: -stats[t]["applications"])

    for t_name in sorted_transforms:
        s = stats[t_name]
        apps = s["applications"]
        eff = s["effective"]
        dec = s["decisive"]
        eff_pct = (eff / apps * 100) if apps > 0 else 0
        dec_pct = (dec / n_evasive * 100) if n_evasive > 0 else 0

        print(f"  {t_name:<22} {apps:>6} {eff:>6} {eff_pct:>6.1f}% "
              f"{dec:>6} {dec_pct:>6.1f}%")

    # Summary
    total_apps = totals["total_applications"]
    total_eff = totals["total_effective"]
    total_dec = totals["total_decisive"]
    print(f"  {'-'*62}")
    eff_total_pct = (total_eff / total_apps * 100) if total_apps > 0 else 0
    print(f"  {'TOTAL':<22} {total_apps:>6} {total_eff:>6} {eff_total_pct:>6.1f}% "
          f"{total_dec:>6}")
    print(f"  Evasive samples: {n_evasive}")
    print()


def print_population_report(
    agent: str, classifier: str,
    stats: Dict[str, Dict], totals: Dict,
):
    """Print usage frequency table for population agents."""
    print(f"\n{'='*80}")
    print(f"  Transform Analysis — {agent} × {classifier}")
    print(f"  Type: population (per-transform effectiveness not computable)")
    print(f"{'='*80}")

    n_samples = totals["n_samples"]
    n_evasive = totals["n_evasive"]

    print(f"\n  {'Transform':<22} {'Uses':>6} {'Pres':>6} {'Pres%':>7} "
          f"{'EvasPres':>8} {'EvasPres%':>9}")
    print(f"  {'-'*65}")

    sorted_transforms = sorted(stats.keys(), key=lambda t: -stats[t]["total_uses"])

    for t_name in sorted_transforms:
        s = stats[t_name]
        uses = s["total_uses"]
        pres = s["samples_present"]
        pres_pct = (pres / n_samples * 100) if n_samples > 0 else 0
        evas_pres = s["samples_evasive_present"]
        evas_pres_pct = (evas_pres / n_evasive * 100) if n_evasive > 0 else 0

        print(f"  {t_name:<22} {uses:>6} {pres:>6} {pres_pct:>6.1f}% "
              f"{evas_pres:>8} {evas_pres_pct:>8.1f}%")

    print(f"  {'-'*65}")
    print(f"  Samples: {n_samples}  |  Evasive: {n_evasive}")
    print()


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def collect_all_rows(
    agent: str, classifier: str,
    results: List[Dict], summary: Dict,
) -> List[Dict]:
    """Collect analysis rows for CSV export."""
    rows = []

    if is_sequential_agent(agent):
        stats, totals = per_step_analysis(results, agent)
        n_evasive = totals["total_evasive"]

        for t_name, s in stats.items():
            apps = s["applications"]
            eff = s["effective"]
            dec = s["decisive"]
            rows.append({
                "classifier": classifier,
                "agent": agent,
                "transform": t_name,
                "applications": apps,
                "effective": eff,
                "effectiveness_rate": round(eff / apps, 4) if apps > 0 else 0,
                "decisive": dec,
                "decisiveness_rate": round(dec / n_evasive, 4) if n_evasive > 0 else 0,
            })

    elif is_population_agent(agent):
        stats, totals = population_analysis(results)
        n_samples = totals["n_samples"]
        n_evasive = totals["n_evasive"]

        for t_name, s in stats.items():
            rows.append({
                "classifier": classifier,
                "agent": agent,
                "transform": t_name,
                "total_uses": s["total_uses"],
                "samples_present": s["samples_present"],
                "presence_rate": round(s["samples_present"] / n_samples, 4) if n_samples > 0 else 0,
                "evasive_presence": s["samples_evasive_present"],
                "evasive_presence_rate": round(
                    s["samples_evasive_present"] / n_evasive, 4
                ) if n_evasive > 0 else 0,
            })

    return rows


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_report(args):
    """Analyze a single results.json file."""
    results, summary = load_run(args.results)
    agent = summary.get("agent", "unknown")
    classifier = summary.get("classifier", "unknown")

    if is_sequential_agent(agent):
        stats, totals = per_step_analysis(results, agent)
        print_sequential_report(agent, classifier, stats, totals)
    elif is_population_agent(agent):
        stats, totals = population_analysis(results)
        print_population_report(agent, classifier, stats, totals)
    else:
        print(f"Unknown agent type: {agent}", file=sys.stderr)
        return 1

    return 0


def cmd_batch(args):
    """Auto-discover and analyze all runs."""
    results_dir = Path(args.results_dir)
    run_version = args.run_version
    all_csv_rows = []

    for clf_dir in sorted(results_dir.iterdir()):
        if not clf_dir.is_dir():
            continue
        version_dir = clf_dir / run_version
        if not version_dir.is_dir():
            continue

        for run_dir in sorted(version_dir.iterdir()):
            results_path = run_dir / "results.json"
            summary_path = run_dir / "summary.json"
            if not results_path.exists() or not summary_path.exists():
                continue

            results, summary = load_run(str(results_path))
            agent = summary.get("agent", "unknown")
            classifier = summary.get("classifier", "unknown")

            if is_sequential_agent(agent):
                stats, totals = per_step_analysis(results, agent)
                print_sequential_report(agent, classifier, stats, totals)
            elif is_population_agent(agent):
                stats, totals = population_analysis(results)
                print_population_report(agent, classifier, stats, totals)

            all_csv_rows.extend(collect_all_rows(agent, classifier, results, summary))

    # Optional CSV export
    if args.csv and all_csv_rows:
        # Collect all possible keys
        all_keys = set()
        for row in all_csv_rows:
            all_keys.update(row.keys())
        # Stable column order
        base_cols = ["classifier", "agent", "transform"]
        other_cols = sorted(all_keys - set(base_cols))
        fieldnames = base_cols + other_cols

        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in all_csv_rows:
                writer.writerow(row)
        print(f"CSV exported to {args.csv}")

    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Transform effectiveness and decisiveness analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See Docs/analysis_tutorial.md for full tutorial.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # --- report ---
    p_report = subparsers.add_parser(
        "report", help="Analyze a single results.json"
    )
    p_report.add_argument("results", help="Path to results.json")

    # --- batch ---
    p_batch = subparsers.add_parser(
        "batch", help="Auto-discover and analyze all runs"
    )
    p_batch.add_argument(
        "--results-dir", default="results",
        help="Root results directory (default: results/)",
    )
    p_batch.add_argument(
        "--run-version", default="run_v5",
        help="Run version subdirectory (default: run_v5)",
    )
    p_batch.add_argument(
        "--csv", default=None,
        help="Export results to CSV file",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    handlers = {
        "report": cmd_report,
        "batch": cmd_batch,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
