"""Collect the numbers the ablation tables and figures need from the run directories.

Reads every run listed in results-summaries/ablation/{curve,single}_map.txt (written by the
abl_*.sh scripts as runs finish) and writes
results-summaries/ablation/runs.csv: run_dir, evasion_rate, total_queries, n_gate_reject
(candidates rejected by the behavior filter: equivalence screen + jump tracker).

Run from the repository root:  python scripts/ablation/collect_runs.py [--root .]
"""
import argparse
import csv
import json
from pathlib import Path

MAPS = Path("results-summaries/ablation")

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".", help="directory that holds results-ablation/")
a = ap.parse_args()

dirs = [line.split()[0] for m in ("curve_map.txt", "single_map.txt") for line in open(MAPS / m)]
with open(MAPS / "runs.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["run_dir", "evasion_rate", "total_queries", "n_gate_reject"])
    for d in dirs:
        s = json.load(open(Path(a.root) / d / "summary.json"))
        assert s["jump_fixup"] == "proof" and s["seed"] == 42, d
        w.writerow([d, s["evasion_rate"], s["total_queries"],
                    s.get("n_gate_reject_equiv", 0) + s.get("n_gate_reject_tracker", 0)])
print(f"wrote {MAPS / 'runs.csv'} ({len(dirs)} runs)")
