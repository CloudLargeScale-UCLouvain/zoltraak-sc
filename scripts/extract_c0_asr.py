"""
Extract C₀ ASR from an main-grid run, filtered to the C_adv-correct sample subset.

Pairs with adv_evaluate_parallel.py --skip-c0: instead of re-attacking C₀,
we lift the main-grid per-sample results and compute ASR on the same samples the
adversarial-training re-attack pass used. The result is merged into reattack.json so
downstream analysis sees C₀ and C_adv side-by-side.

Correctness prerequisite:
  the adversarial-training re-attack sample set MUST match what this script extracts.
  adv_evaluate_parallel.py now uses (6-way common intersection ∩ C_adv-correct)
  when the 6-way file exists, which lines up with how the main grid selected samples.

Usage:
    # Auto-discover the main-grid run by reading each run's summary.json.
    # Uses the seed recorded in reattack.json (written by adv_evaluate_parallel.py).
    python scripts/extract_c0_asr.py \
        --dataset phishing1 --classifier gat_cfg \
        --rq1-root results \
        --reattack-json results-adv-training/adv-training/phishing1/gat_cfg/cadv_random/reattack.json

    # Override seed if reattack.json doesn't have one or you need a specific one:
    python scripts/extract_c0_asr.py ... --seed 42

    # Pin a specific main-grid run directory (bypasses auto-discovery, single agent):
    python scripts/extract_c0_asr.py ... --agent random \
        --rq1-run-dir results/phishing1/gat_cfg/run_000_random_soft
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse

from core.dataset_registry import DATASETS


# Maps re-attack agent name → main-grid run-directory suffix. The main grid
# (scripts/attack-all.sh) creates directories like run_000_random_soft,
# run_002_ga_soft, run_003_ga_hard; we use the suffix to exclude the
# hard-label variant when the adversarial-training re-attack used the soft one.
AGENT_RUNDIR_SUFFIX = {
    "random": "random_soft",
    "mab":    "mab_soft",
    "ga":     "ga_soft",
}


def find_rq1_run_dir(rq1_clf_dir: Path, agent: str, seed: int) -> Path | None:
    """Scan run_XXX directories under rq1_clf_dir and return the one whose
    summary.json matches (agent, seed). Returns None if nothing matches.

    Prefers dirs whose name ends with the expected suffix (e.g. `_random_soft`)
    so we reject `_ga_hard` when the caller asks for `ga`.
    """
    suffix = AGENT_RUNDIR_SUFFIX.get(agent)
    if suffix is None:
        print(f"  WARNING: unknown agent '{agent}'; no suffix filter")

    for run_dir in sorted(rq1_clf_dir.glob("run_*")):
        if suffix and not run_dir.name.endswith(suffix):
            continue
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        try:
            summary = json.loads(summary_path.read_text())
        except json.JSONDecodeError:
            continue
        if summary.get("agent") == agent and int(summary.get("seed", -1)) == seed:
            return run_dir
    return None


def filter_c0_results(results_json: Path, keep_names: set) -> dict:
    """Load an main-grid results.json and aggregate only entries whose name is in
    keep_names — i.e. the exact set of samples re-attacked against C_adv.

    Returns a dict shaped like adv_evaluate_parallel.py's attack_results['c0']
    entries so reattack.json stays uniform.
    """
    results = json.loads(results_json.read_text())

    by_name = {r["name"]: r for r in results if "name" in r}
    filtered = [by_name[name] for name in keep_names if name in by_name]

    n = len(filtered)
    n_evasions = sum(1 for r in filtered if r.get("evasive"))
    avg_steps = (sum(r.get("steps", 0) for r in filtered) / n) if n else 0.0
    avg_queries = (sum(r.get("queries", 0) for r in filtered) / n) if n else 0.0
    n_missing = len(keep_names) - n

    return {
        "source": "rq1_filtered",
        "rq1_results": str(results_json),
        "n_requested": len(keep_names),
        "n_matched": n,
        "n_missing_from_rq1": n_missing,
        "n_samples": n,
        "n_evasions": n_evasions,
        "evasion_rate": (n_evasions / n) if n else 0.0,
        "avg_steps": round(avg_steps, 3),
        "avg_queries": round(avg_queries, 3),
        "per_sample": filtered,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    p.add_argument("--classifier", required=True)
    p.add_argument("--cadv-dir", type=str, default=None,
                   help="Directory with test_correct_indices.json "
                        "(default: models/<ds>/<clf>_cadv_random)")
    p.add_argument("--agent", type=str, default=None,
                   help="Process only this agent (default: all agents present in reattack.json)")
    p.add_argument("--seed", type=int, default=None,
                   help="Seed used for the adversarial-training re-attack pass (defaults to the seed recorded in reattack.json)")
    p.add_argument("--rq1-root", type=str, default="results")
    p.add_argument("--rq1-run-dir", type=str, default=None,
                   help="Pin the main-grid run dir; bypasses auto-discovery (requires --agent)")
    p.add_argument("--reattack-json", type=str, required=True,
                   help="Target reattack.json to merge C₀ numbers into")
    args = p.parse_args()

    ds = args.dataset
    clf = args.classifier
    reattack_path = Path(args.reattack_json)

    if not reattack_path.exists():
        print(f"ERROR: {reattack_path} not found (run adv_evaluate_parallel.py --skip-c0 first)")
        sys.exit(1)
    reattack = json.loads(reattack_path.read_text())

    # Resolve the seed: CLI flag wins, then reattack.json's recorded seed, else error.
    seed = args.seed if args.seed is not None else reattack.get("seed")
    if seed is None:
        print("ERROR: no seed specified and reattack.json has no 'seed' field.")
        print("Pass --seed explicitly.")
        sys.exit(1)

    reattack.setdefault("attack", {})
    reattack["attack"].setdefault("c0", [])

    cadv_by_agent = {r["agent"]: r for r in reattack["attack"].get("cadv", [])}
    if args.agent:
        agents = [args.agent]
    else:
        agents = list(cadv_by_agent.keys())
    if not agents:
        print("ERROR: no agents found in reattack.json (empty?)"); sys.exit(1)

    rq1_clf_dir = Path(args.rq1_root) / ds / clf
    c0_summaries = []
    for agent in agents:
        # The C₀ subset is literally "the samples re-attacked against C_adv"
        # for this agent — read their names straight from reattack.json and
        # look them up in the main grid.
        cadv_entry = cadv_by_agent.get(agent)
        if cadv_entry is None or not cadv_entry.get("per_sample"):
            print(f"  {agent}: SKIP — no per-sample list for C_adv in reattack.json")
            continue
        keep_names = {e["name"] for e in cadv_entry["per_sample"]}

        if args.rq1_run_dir:
            run_dir = Path(args.rq1_run_dir)
        else:
            run_dir = find_rq1_run_dir(rq1_clf_dir, agent, int(seed))
            if run_dir is None:
                print(f"  {agent}: SKIP — no main-grid run matches (agent={agent}, seed={seed}) "
                      f"under {rq1_clf_dir}")
                continue

        results_json = run_dir / "results.json"
        if not results_json.exists():
            print(f"  {agent}: SKIP — {results_json} missing"); continue

        summary = filter_c0_results(results_json, keep_names)
        summary["agent"] = agent
        summary["seed"] = seed
        c0_summaries.append(summary)
        missing = summary["n_missing_from_rq1"]
        miss_note = f" (missing from the main grid: {missing})" if missing else ""
        print(f"  {agent:<8} seed={seed}  n={summary['n_samples']:>4}/{summary['n_requested']}  "
              f"evasions={summary['n_evasions']:>4}  "
              f"ASR={summary['evasion_rate']:.3%}  "
              f"(from {run_dir.name}){miss_note}")

    reattack["attack"]["c0"] = c0_summaries
    reattack["c0_extracted_from_rq1"] = True
    reattack_path.write_text(json.dumps(reattack, indent=2))
    print(f"\nMerged C₀ numbers into {reattack_path}")


if __name__ == "__main__":
    main()
