"""GA-soft T=5 (results-ga-length/t5) and T=10 (results-ga-length/t10) vs T=30 (main grid, results/), seed 42.
Run from the repository root. Writes results-summaries/ga-length/ga_length_asr_cost.csv and prints a markdown table.
ASR = attack evasions / all contracts (n_evasions_from_attack / n_samples): a contract the classifier
already labels benign before any transform (n_already_benign, seen only in a few GPU runs) is not counted.
Bytes: avg_bytes_added from summary.json (mean over all attacked contracts, failures included)
and the median over contracts evasive after the attack only, from results.json."""
import csv, glob, json, statistics
from pathlib import Path

DATASETS = ["phishing1_PhishingHook", "phishing2_sizematched", "honeypots_matched", "ponzi", "rug_pull"]
DS_LABEL = {"phishing1_PhishingHook": "Phishing-1", "phishing2_sizematched": "Phishing-2",
            "honeypots_matched": "Honeypot", "ponzi": "Ponzi", "rug_pull": "Rug pull"}
CLFS = ["opcode_histogram", "forta_ngram", "cnn_bytecode", "eca_efficientnet", "gat_cfg", "gcn_cfg"]


def load(pattern):
    runs = [Path(p).parent for p in glob.glob(pattern)]
    runs = [d for d in runs if json.loads((d / "summary.json").read_text())["seed"] == 42]
    assert len(runs) == 1, (pattern, runs)
    s = json.loads((runs[0] / "summary.json").read_text())
    r = json.loads((runs[0] / "results.json").read_text())
    return s, r


rows = []
for ds in DATASETS:
    for clf in CLFS:
        s30, r30 = load(f"results/{ds}/{clf}/run_*_ga_soft/summary.json")
        s5, r5 = load(f"results-ga-length/t5/{ds}/{clf}/run_*_ga_soft/summary.json")
        s10, r10 = load(f"results-ga-length/t10/{ds}/{clf}/run_*_ga_soft/summary.json")
        assert (s30["max_steps"], s10["max_steps"], s5["max_steps"]) == (30, 10, 5)
        assert s30["jump_fixup"] == s10["jump_fixup"] == s5["jump_fixup"] == "proof"
        assert not s10["hard_label"] and not s5["hard_label"]
        assert [x["name"] for x in r30] == [x["name"] for x in r10] == [x["name"] for x in r5], (ds, clf)
        med = lambda r: statistics.median([x["bytes_added"] for x in r
                                           if x["evasive"] and x.get("note") != "already_benign"])
        asr = lambda s: round(s["n_evasions_from_attack"] / s["n_samples"], 3)
        rows.append({
            "dataset": DS_LABEL[ds], "classifier": clf, "n": s5["n_samples"],
            "asr_t30": asr(s30), "asr_t10": asr(s10), "asr_t5": asr(s5),
            "already_benign_t30": s30["n_already_benign"], "already_benign_t10": s10["n_already_benign"],
            "already_benign_t5": s5["n_already_benign"],
            "queries_t30": s30["avg_queries"], "queries_t10": s10["avg_queries"], "queries_t5": s5["avg_queries"],
            "bytes_mean_t30": round(s30["avg_bytes_added"]), "bytes_mean_t10": round(s10["avg_bytes_added"]),
            "bytes_mean_t5": round(s5["avg_bytes_added"]),
            "bytes_median_evasive_t30": round(med(r30)), "bytes_median_evasive_t10": round(med(r10)),
            "bytes_median_evasive_t5": round(med(r5)),
            "core_hours_t30": round(s30["elapsed_seconds"] * s30["workers"] / 3600, 2),
            "core_hours_t10": round(s10["elapsed_seconds"] * s10["workers"] / 3600, 2),
            "core_hours_t5": round(s5["elapsed_seconds"] * s5["workers"] / 3600, 2),
        })

out = Path("results-summaries/ga-length/ga_length_asr_cost.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("| Dataset | Classifier | n | ASR T=30 | T=10 | T=5 | Already benign T=30 | T=10 | T=5 | Queries T=30 | T=10 | T=5 | "
      "Bytes mean T=30 | T=10 | T=5 | Bytes median (evasive) T=30 | T=10 | T=5 | core-h T=30 | T=10 | T=5 |")
print("|" + "---|" * 21)
for x in rows:
    print("| " + " | ".join(str(v) for v in x.values()) + " |")
print(f"\nwrote {out} ({len(rows)} cells)")
