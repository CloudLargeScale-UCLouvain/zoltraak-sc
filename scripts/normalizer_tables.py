"""Normalizer rows of tab:def-amr and tab:def-fpr, and tab:normalizer, from results-summaries/normalizer/.

Inputs per dataset (written by the normalizer experiment, see scripts/normalizer_eval.py):
  amr_<ds>.csv         ASR (%) of each attacker against the original model (ASR_base), the
                       normalizer in front of the retrained model (ASR_normalizer), and the same
                       with the rule that labels malicious every contract the normalizer gives up
                       on (ASR_normalizer_flag); seed 42
  clean_<ds>.json      clean test set: FPR of the original model on raw input ("raw") and of the
                       retrained model on normalized input ("normalized")
  flag_check_<ds>.txt  clean test set: FPR of the retrained model with the rule ("flag")

AMR = 100 * (1 - ASR_defended / ASR_base), recomputed from the ASR columns.
tab:def-amr reports the lowest AMR over Random, MAB and GA-soft; tab:normalizer the min-max over
the five tasks per (classifier, attacker), rounded to integers.
Run from the repository root:  python scripts/normalizer_tables.py
"""
import csv
import json
import re
from pathlib import Path

D = Path("results-summaries/normalizer")
DS = ["phishing1_PhishingHook", "phishing2_sizematched", "rug_pull", "ponzi", "honeypots_matched"]
DEF_DS = ["phishing1_PhishingHook", "rug_pull"]
CLF = [("opcode_histogram", "HSC"), ("forta_ngram", "Forta"), ("cnn_bytecode", "CNN"),
       ("eca_efficientnet", "ECA"), ("gcn_cfg", "GCN"), ("gat_cfg", "GAT")]
ATK = [("random", "Random"), ("mab", "MAB"), ("ga", "GA-soft")]


def amr(base, defended):
    return 100 * (1 - float(defended) / float(base))


def load_amr(ds):
    rows = {(r["classifier"], r["attacker"]): r for r in csv.DictReader(open(D / f"amr_{ds}.csv"))}
    out = {}
    for (c, a), r in rows.items():
        out[(c, a)] = (amr(r["ASR_base"], r["ASR_normalizer"]), amr(r["ASR_base"], r["ASR_normalizer_flag"]))
    return out


def load_fpr(ds):
    clean = json.load(open(D / f"clean_{ds}.json"))["models"]
    flag = {}
    for line in open(D / f"flag_check_{ds}.txt"):
        m = re.match(r"(\w+)\s+flag\s+acc \S+\s+FPR (\S+)", line)
        if m:
            flag[m.group(1)] = float(m.group(2))
    return {c: (100 * (clean[c]["normalized"]["fpr"] - clean[c]["raw"]["fpr"]),
                100 * (flag[c] - clean[c]["raw"]["fpr"])) for c, _ in CLF}


def fmt(x):
    x = round(x, 1) + 0.0
    return f"${x:.1f}$" if x < 0 else f"{x:.1f}"


def signed(x):
    return f"${round(x, 1) + 0.0:+.1f}$"


print("% tab:def-amr, normalizer rows (lowest AMR over Random, MAB, GA-soft)")
for ds in DEF_DS:
    a = load_amr(ds)
    for i, name in enumerate(["Normalizer", r"Norm.\ $+$ rule"]):
        cells = [fmt(min(a[(c, k)][i] for k, _ in ATK)) for c, _ in CLF]
        print(f"{ds:24s} & {name} & " + " & ".join(cells) + r" \\")

print("\n% tab:def-fpr, normalizer rows (change in FPR, pp)")
for ds in DEF_DS:
    f = load_fpr(ds)
    for i, name in enumerate(["Normalizer", r"Norm.\ $+$ rule"]):
        print(f"{ds:24s} & {name} & " + " & ".join(signed(f[c][i]) for c, _ in CLF) + r" \\")

print("\n% tab:normalizer (AMR %, min--max over the five tasks)")
all_amr = {ds: load_amr(ds) for ds in DS}
for c, label in CLF:
    cells = []
    for i in (0, 1):
        for k, _ in ATK:
            v = [round(all_amr[ds][(c, k)][i]) for ds in DS]
            cells.append(f"${min(v)}$--${max(v)}$")
    print(f"{label:5s} & " + " & ".join(cells) + r" \\")
