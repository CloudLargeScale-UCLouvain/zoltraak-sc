#!/usr/bin/env python3
"""Bootstrap 95% confidence intervals for per-cell ASR.

Two goals:

  1. Report confidence intervals rather than bare mean +/- std, especially on
     the small tasks (Ponzi n=93, Honeypot n=75).
  2. Distinguish "100%" cells that reflect a *ceiling effect on a tiny sample*
     from *genuinely saturated* evasion on a large one.

Method
------
For each (dataset, classifier, optimizer) cell the sampling unit is the n
attacked contracts. Each contract's
outcome is its mean evasion over the 3 seeds, so a contract that evades in 2 of
3 seeds contributes 0.667.

  * Bootstrap CI (reported) -- resample the n contracts with replacement B
    times, recompute ASR, take the 2.5/97.5 percentiles. This is the interval
    reported, and it is correct for every interior cell, including
    all of the small-task cells (their ASR is well away from 0 and 100%).

  * Exact binomial lower bound (boundary check only) -- a percentile bootstrap
    of an all-success sample resamples only successes, so at ASR = 100% it
    collapses to [100, 100] with zero width *regardless of n*, and cannot tell a
    tiny-sample ceiling from real saturation. For those cells we add the exact
    (Clopper-Pearson) lower bound for k = n successes, 0.025^(1/n), whose value
    depends on n and so makes the ceiling-vs-saturated distinction.

A near-saturated cell (ASR >= 99%) is labelled:
  * saturated -- large task (n >= 150); the exact bound confirms the ~100%.
  * ceiling   -- small task (n < 150); a 100% here would be a small-sample
                 ceiling.

Usage
-----
  python3 scripts/stats/asr_confidence_intervals.py \
      --root results --out results-summaries/asr_confidence_intervals.csv

The default --root (results) reproduces the paper's ASR table.
"""
import argparse
import csv
import glob
import json
import os
import statistics
from collections import defaultdict

import numpy as np

_AGENT = {"mab": "mab_soft", "random": "random_soft"}
SMALL_TASK_MAX_N = 150  # below this, a 100% cell would be a ceiling effect


def agent_label(agent, hard_label):
    """Map (agent, hard_label) to the paper's optimizer name."""
    if agent == "ga":
        return "ga_hard" if hard_label else "ga_soft"
    return _AGENT.get(agent, agent)


def bootstrap(per_contract, n_boot, rng):
    """Percentile bootstrap 95% interval, resampling contracts with replacement."""
    a = np.asarray(per_contract, dtype=float)
    n = a.size
    if n == 0:
        return (0.0, 1.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = a[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def exact_lower_at_saturation(n, alpha=0.05):
    """Clopper-Pearson lower bound for k = n successes: (alpha/2)^(1/n)."""
    if n == 0:
        return 0.0
    return (alpha / 2) ** (1.0 / n)


# Same exclusion as aggregate.py / analyze_transforms.py: probe datasets are
# attacked with a narrowed (single-classifier) intersection, so their n and ASR
# are not comparable to a grid cell and must not reach a paper table.
SKIP_DATASETS = {"adv-training", "ponzi_probe", "ponzi_matched"}


def collect(root):
    """cell (dataset, classifier, agent) -> {contract_name -> [evasive per seed]}."""
    cells = defaultdict(lambda: defaultdict(list))
    for sp in glob.glob(os.path.join(root, "**", "summary.json"), recursive=True):
        rp = os.path.join(os.path.dirname(sp), "results.json")
        if not os.path.exists(rp):
            continue
        s = json.load(open(sp))
        agent = agent_label(s.get("agent"), s.get("hard_label", False))
        dataset = s.get("dataset") or os.path.relpath(sp, root).split(os.sep)[0]
        if dataset in SKIP_DATASETS:
            continue
        classifier = s.get("classifier")
        for r in json.load(open(rp)):
            cells[(dataset, classifier, agent)][r["name"]].append(
                1.0 if r.get("evasive") else 0.0)
    return cells


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results",
                    help="results tree to read (default: results)")
    ap.add_argument("--out", default="results-summaries/asr_confidence_intervals.csv")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    cells = collect(args.root)
    rows = []
    for (dataset, classifier, agent), contracts in sorted(cells.items()):
        per_contract = [statistics.mean(v) for v in contracts.values()]
        n = len(per_contract)
        n_seeds = max((len(v) for v in contracts.values()), default=0)
        asr = statistics.mean(per_contract) if per_contract else 0.0
        b_lo, b_hi = bootstrap(per_contract, args.bootstrap, rng)
        # exact lower bound only where the bootstrap is degenerate (ASR == 100%)
        exact_lo = round(exact_lower_at_saturation(n), 4) if asr >= 0.9999 else ""
        flag = ""
        if asr >= 0.99:
            flag = "ceiling" if n < SMALL_TASK_MAX_N else "saturated"
        rows.append(dict(
            dataset=dataset, classifier=classifier, agent=agent,
            n_contracts=n, n_seeds=n_seeds, asr=round(asr, 4),
            boot_lo=round(b_lo, 4), boot_hi=round(b_hi, 4),
            exact_lo_at_saturation=exact_lo, flag=flag))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} cells -> {args.out}\n")

    print("=== widest bootstrap CIs (most uncertain cells) ===")
    for r in sorted(rows, key=lambda r: r["boot_hi"] - r["boot_lo"], reverse=True)[:8]:
        print("  %-22s %-16s %-11s n=%3d  ASR=%5.1f  95%% CI=[%5.1f, %5.1f]  (+/-%.1f)" % (
            r["dataset"], r["classifier"], r["agent"], r["n_contracts"],
            100 * r["asr"], 100 * r["boot_lo"], 100 * r["boot_hi"],
            100 * (r["boot_hi"] - r["boot_lo"]) / 2))

    print("\n=== ASR = 100% cells: n and exact binomial lower bound (ceiling vs saturated) ===")
    sat = [r for r in rows if r["asr"] >= 0.9999]
    for r in sorted(sat, key=lambda r: r["n_contracts"]):
        print("  %-22s %-16s %-11s n=%3d  ASR=100.0  exact lower=%.1f  %s" % (
            r["dataset"], r["classifier"], r["agent"], r["n_contracts"],
            100 * r["exact_lo_at_saturation"], r["flag"]))
    n_ceiling = sum(1 for r in rows if r["flag"] == "ceiling")
    print(f"\nnear-100% cells on small tasks (ceiling risk): {n_ceiling}")


if __name__ == "__main__":
    main()
