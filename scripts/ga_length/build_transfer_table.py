"""Transferability of GA-soft evasive contracts at T=30, T=10, T=5 (seed 42).
Run from the repository root.
  T=10, T=5: per-slice CSVs in results-summaries/ga-length/slices/ (scripts/ga_length/run_transferability.sh)
  T=30:      seed-42 ga_soft rows of results-summaries/transferability_per_seed.csv
Transfer rate = share of the source classifier's evasive contracts that the target labels benign.
Writes to results-summaries/ga-length/:
  transferability_per_pair.csv  one row per (dataset, source, target, T)
  transferability_summary.csv   mean over the 30 (source, target) pairs per dataset and T, and over all datasets"""
import csv, glob, json, statistics
from collections import defaultdict
from pathlib import Path

OUT = Path("results-summaries/ga-length")
DS_LABEL = {"phishing1_PhishingHook": "Phishing-1", "phishing2_sizematched": "Phishing-2",
            "honeypots_matched": "Honeypot", "ponzi": "Ponzi", "rug_pull": "Rug pull"}
ROOTS = {"30": "results", "10": "results-ga-length/t10", "5": "results-ga-length/t5"}


def n_evasions(T, ds, clf):
    s = [json.loads(Path(p).read_text()) for p in glob.glob(f"{ROOTS[T]}/{ds}/{clf}/run_*_ga_soft/summary.json")]
    s = [x for x in s if x["seed"] == 42]
    assert len(s) == 1, (T, ds, clf)
    # evasive_bytecodes.txt has an empty line for each contract already benign before the attack
    # (n_already_benign); run_transferability.py skips empty lines, so compare with the attack evasions.
    return s[0]["n_evasions_from_attack"]


rows = []
for r in csv.DictReader(open("results-summaries/transferability_per_seed.csv")):
    if r["agent"] == "ga_soft" and r["seed"] == "42":
        rows.append({**r, "T": "30"})
for T in ("10", "5"):
    for p in sorted(glob.glob(str(OUT / "slices" / f"t{T}_*_seed.csv"))):
        rows += [{**r, "T": T} for r in csv.DictReader(open(p))]

# Each (T, dataset) must have all 30 ordered pairs, and the source count must equal the run's n_evasions_from_attack.
count = defaultdict(int)
for r in rows:
    count[(r["T"], r["dataset"])] += 1
    assert int(r["n_source_evasive"]) == n_evasions(r["T"], r["dataset"], r["source"]), r
assert sorted(count.values()) == [30] * 15, count

OUT.mkdir(exist_ok=True)
fields = ["dataset", "source", "target", "T", "n_source_evasive", "n_target_evaded", "transfer_rate"]
rows.sort(key=lambda r: (r["dataset"], r["source"], r["target"], -int(r["T"])))
with (OUT / "transferability_per_pair.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

rate = {(r["T"], r["dataset"], r["source"], r["target"]): float(r["transfer_rate"]) for r in rows}
summ = []
for ds in list(DS_LABEL) + ["all"]:
    line = {"dataset": DS_LABEL.get(ds, "All datasets")}
    for T in ("30", "10", "5"):
        v = [x for (t, d, _, _), x in rate.items() if t == T and (ds == "all" or d == ds)]
        line[f"mean_t{T}"] = round(statistics.mean(v), 3)
    pairs = [(d, s, g) for (t, d, s, g) in rate if t == "30" and (ds == "all" or d == ds)]
    for T in ("10", "5"):
        diff = [rate[(T, d, s, g)] - rate[("30", d, s, g)] for d, s, g in pairs]
        line[f"pairs_lower_t{T}"] = sum(x < -0.05 for x in diff)
        line[f"pairs_higher_t{T}"] = sum(x > 0.05 for x in diff)
    summ.append(line)
with (OUT / "transferability_summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0]))
    w.writeheader()
    w.writerows(summ)

print("| Dataset | Mean T=30 | T=10 | T=5 | Pairs >5 pt lower T=10 | higher T=10 | lower T=5 | higher T=5 |")
print("|---|---|---|---|---|---|---|---|")
for x in summ:
    print("| " + " | ".join(str(v) for v in x.values()) + " |")
print(f"\nwrote {OUT}/transferability_per_pair.csv ({len(rows)} rows) and transferability_summary.csv")
