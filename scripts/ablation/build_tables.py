"""Build tab:catalog-size, tab:loo and tab:mab-dominant from the ablation runs.

Definitions:
  catalog-size: smallest k whose MAB ASR >= 0.9 x ASR at k=12 (same curve).
  loo:          max over transforms of (Random full-catalog ASR, seed 42, main grid)
                - (Random ASR with that transform removed), in pp; transform shown
                only if the rounded drop is >= 1.
  mab-dominant: rank-1 transform of the main-grid mab_dominant.csv.
Inputs: results-summaries/ablation/runs.csv (scripts/ablation/collect_runs.py) for the
ablation runs listed in results-summaries/ablation/{single,curve}_map.txt, and the seed-42
random_soft rows of results-summaries/asr_per_seed.csv for the main grid.
Run from the repository root:  python scripts/ablation/build_tables.py results-summaries/ablation
"""
import collections
import csv
import sys
from pathlib import Path
MAPS = Path("results-summaries/ablation")
GRID = Path("results-summaries/asr_per_seed.csv")
DOM = Path("results-summaries/mab_dominant.csv")
OUT = Path(sys.argv[1])

DS = ["phishing1_PhishingHook", "phishing2_sizematched", "rug_pull", "ponzi", "honeypots_matched"]
DS_TEX = {"phishing1_PhishingHook": r"\datasetPhishingOne", "phishing2_sizematched": r"\datasetPhishingTwo",
          "rug_pull": r"\datasetRugPull", "ponzi": r"\datasetPonzi", "honeypots_matched": r"\datasetHoneypot"}
CLF = ["opcode_histogram", "forta_ngram", "cnn_bytecode", "eca_efficientnet", "gcn_cfg", "gat_cfg"]
CLF_TEX = {"opcode_histogram": "HSC", "forta_ngram": "Forta", "cnn_bytecode": "CNN",
           "eca_efficientnet": "ECA", "gcn_cfg": "GCN", "gat_cfg": "GAT"}


def macro(t):
    return r"\transId" + "".join(w.capitalize() for w in t.split("_"))


RUNS = {r["run_dir"]: float(r["evasion_rate"]) for r in csv.DictReader(open(MAPS / "runs.csv"))}


def asr(run_dir):
    return RUNS[run_dir]


curve = collections.defaultdict(dict)
for line in open(MAPS / "curve_map.txt"):
    d, ds, clf, k, *_ = line.split()
    curve[(ds, clf)][int(k[2:])] = asr(d)

loo, single = collections.defaultdict(dict), collections.defaultdict(dict)
for line in open(MAPS / "single_map.txt"):
    d, ds, clf, mode, t = line.split()
    (loo if mode == "loo" else single)[(ds, clf)][t] = asr(d)

ref = {}
for r in csv.DictReader(open(GRID)):
    if r["agent"] == "random_soft" and r["seed"] == "42":
        ref[(r["dataset"], r["classifier"])] = float(r["asr"])

rows = []
for ds in DS:
    for clf in CLF:
        c = curve[(ds, clf)]
        kstar = next(k for k in sorted(c) if c[k] >= 0.9 * c[12])
        drops = {t: ref[(ds, clf)] - v for t, v in loo[(ds, clf)].items()}
        worst = max(drops, key=drops.get)
        rows.append(dict(dataset=ds, classifier=clf, asr_k12=round(c[12], 4), kstar90=kstar,
                         ref_random_full=round(ref[(ds, clf)], 4), worst_loo=worst,
                         worst_loo_drop_pp=round(100 * drops[worst], 2), n_curve=len(c),
                         n_loo=len(loo[(ds, clf)]), n_single=len(single[(ds, clf)])))
cell = {(r["dataset"], r["classifier"]): r for r in rows}
with open(OUT / "ablation_cells.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

with open(OUT / "curve_asr.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["dataset", "classifier"] + [f"k{k}" for k in range(1, 13)])
    for ds in DS:
        for clf in CLF:
            w.writerow([ds, clf] + [round(curve[(ds, clf)][k], 4) for k in range(1, 13)])

# tab:catalog-size body
cat = []
for ds in DS:
    cat.append(f"{DS_TEX[ds]:<20}& " + " & ".join(str(cell[(ds, c)]["kstar90"]) for c in CLF) + r" \\")

# tab:loo body
lo = []
for ds in DS:
    parts = []
    for c in CLF:
        r = cell[(ds, c)]
        d = max(0, round(r["worst_loo_drop_pp"]))
        parts.append(f"${d}$~{macro(r['worst_loo'])}" if d >= 1 else f"${d}$")
    lo.append(f"{DS_TEX[ds]} & " + " & ".join(parts) + r" \\")

# tab:mab-dominant body + caption counts
top = {(r["dataset"], r["classifier"]): r["transform"] for r in csv.DictReader(open(DOM)) if r["rank"] == "1"}
dom = []
for c in CLF:
    dom.append(CLF_TEX[c])
    cells = [f"  & {macro(top[(ds, c)])}" for ds in DS]
    dom.extend(cells[:-1] + [cells[-1] + r" \\"])
cnt = collections.Counter(top[(ds, c)] for ds in DS for c in CLF)
counts = ", ".join(f"{macro(t)}~(${n}$)" for t, n in sorted(cnt.items(), key=lambda x: (-x[1], x[0])))

(OUT / "tables.tex").write_text("\n".join(
    ["% tab:catalog-size body"] + cat + ["", "% tab:loo body"] + lo +
    ["", "% tab:mab-dominant body"] + dom + ["", "% tab:mab-dominant caption counts", counts]) + "\n")
print(open(OUT / "tables.tex").read())
print("k* range", min(r["kstar90"] for r in rows), "-", max(r["kstar90"] for r in rows))
print("cells with negative worst drop (shown as 0):", sum(r["worst_loo_drop_pp"] < 0 for r in rows))
print("counts curve/loo/single:", {(r["n_curve"], r["n_loo"], r["n_single"]) for r in rows})
