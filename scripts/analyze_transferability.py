"""Cross-cutting summaries of the transferability matrices.

`run_transferability.py` produces one matrix per (dataset, agent). This script
answers the questions that only appear once you pool across them:

  1. by-agent      -- does MAB or GA produce more portable adversarial examples?
  2. by-dataset    -- which tasks yield portable examples?
  3. pooled matrix -- source x target, averaged over datasets and agents
  4. hardness      -- is a classifier that is HARD to attack also a good source?
                      (joins main-grid ASR from asr_per_seed.csv with source/target averages)
  5. bloat         -- bytes added vs transfer rate, per agent

Pooling convention: every (dataset, agent) cell counts EQUALLY (unweighted mean
of the per-cell rate_mean). Weighting by source-set size would let phishing1
(the largest attack set) dominate ponzi (the smallest), which is not what "does this transfer" asks.
--weighted reports the sample-weighted variant alongside, since the two answer
different questions.

The +- figures are the spread ACROSS pooled cells, not seed noise. Seed noise is
already in rate_std in transferability_agg.csv and is much smaller.

Usage:
    python scripts/analyze_transferability.py
    python scripts/analyze_transferability.py --latex        # LaTeX bodies
    python scripts/analyze_transferability.py --weighted

Needs: results-summaries/transferability_agg.csv (written by scripts/run_transferability.py)
and results-summaries/asr_per_seed.csv (written by scripts/aggregate.py).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CLASSIFIERS = ["cnn_bytecode", "eca_efficientnet", "gcn_cfg", "gat_cfg",
               "forta_ngram", "opcode_histogram"]
DATASETS = ["phishing1", "rug_pull", "phishing2",
            "ponzi", "honeypots"]
SHORT = {"cnn_bytecode": "CNN", "eca_efficientnet": "ECA", "gcn_cfg": "GCN",
         "gat_cfg": "GAT", "forta_ngram": "Forta", "opcode_histogram": "HSC"}
DS_SHORT = {"phishing1": "Phish-1", "rug_pull": "Rug",
            "phishing2": "Phish-2", "ponzi": "Ponzi",
            "honeypots": "Honey"}


def spearman(xs, ys):
    """Rank correlation, no scipy. Returns None if fewer than 3 points."""
    n = len(xs)
    if n < 3:
        return None

    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):            # average ties
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def load_agg(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["rate_mean"] = float(r["rate_mean"])
        r["rate_std"] = float(r["rate_std"])
        r["n_source_mean"] = float(r["n_source_mean"])
    return rows


def load_rq1(asr_csv):
    """Per-classifier main-grid ASR and per-agent bytes added, from aggregate.py's per-seed CSV."""
    asr, bytes_by_agent = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(asr_csv)):
        if r["dataset"] not in DATASETS:
            continue
        asr[r["classifier"]].append(float(r["asr"]))
        bytes_by_agent[r["agent"]].append(float(r["avg_bloat_bytes"] or 0))
    return asr, bytes_by_agent


def summarize(rows, key, weighted=False):
    """mean/median/spread of rate_mean grouped by `key(row)`."""
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    out = {}
    for k, rs in g.items():
        v = [r["rate_mean"] for r in rs]
        w = [r["n_source_mean"] for r in rs]
        out[k] = {
            "n": len(v),
            "mean": st.mean(v),
            "median": st.median(v),
            "std": st.pstdev(v) if len(v) > 1 else 0.0,
            "min": min(v), "max": max(v),
            "wmean": (sum(a * b for a, b in zip(v, w)) / sum(w)) if weighted and sum(w) else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agg", type=Path,
                    default=REPO / "results-summaries" / "transferability_agg.csv")
    ap.add_argument("--asr-csv", type=Path,
                    default=REPO / "results-summaries" / "asr_per_seed.csv",
                    help="Main-grid per-seed ASR (scripts/aggregate.py)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results-summaries")
    ap.add_argument("--weighted", action="store_true",
                    help="also report source-size-weighted means")
    ap.add_argument("--latex", action="store_true",
                    help="emit LaTeX table bodies instead of plain text")
    args = ap.parse_args()

    if not args.agg.exists():
        raise SystemExit(f"missing {args.agg} -- run scripts/run_transferability.py first")
    rows = load_agg(args.agg)
    asr, bytes_by_agent = load_rq1(args.asr_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    W = args.weighted

    # ---------------------------------------------------------------- 1. agent
    by_agent = summarize(rows, lambda r: r["agent"], W)
    # ---------------------------------------------------------------- 2. dataset
    by_ds = summarize(rows, lambda r: r["dataset"], W)
    # ------------------------------------------------------- 3. pooled matrix
    cell = {}
    for s in CLASSIFIERS:
        for t in CLASSIFIERS:
            if s == t:
                continue
            v = [r["rate_mean"] for r in rows if r["source"] == s and r["target"] == t]
            if v:
                cell[(s, t)] = (st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0, len(v))
    def avg(v):   # nan for a classifier with no transfer rows
        return st.mean(v) if v else float("nan")
    src_avg = {s: avg([r["rate_mean"] for r in rows if r["source"] == s]) for s in CLASSIFIERS}
    tgt_avg = {t: avg([r["rate_mean"] for r in rows if r["target"] == t]) for t in CLASSIFIERS}
    # ------------------------------------------------------------ 4. hardness
    hard = []
    for c in CLASSIFIERS:
        if c in asr and not math.isnan(src_avg[c]) and not math.isnan(tgt_avg[c]):
            hard.append({"classifier": c, "rq1_asr": st.mean(asr[c]),
                         "as_source": src_avg[c], "as_target": tgt_avg[c]})
    rho_src = spearman([h["rq1_asr"] for h in hard], [h["as_source"] for h in hard])
    rho_tgt = spearman([h["rq1_asr"] for h in hard], [h["as_target"] for h in hard])

    # ------------------------------------------------------------------ write
    def wcsv(name, fields, data):
        p = args.out_dir / name
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(data)
        return p

    wcsv("transferability_by_agent.csv",
         ["agent", "n", "mean", "median", "std", "min", "max"],
         [dict(agent=k, **v) for k, v in sorted(by_agent.items())])
    wcsv("transferability_by_dataset.csv",
         ["dataset", "n", "mean", "median", "std", "min", "max"],
         [dict(dataset=k, **v) for k, v in sorted(by_ds.items(),
                                                  key=lambda kv: DATASETS.index(kv[0]))])
    wcsv("transferability_matrix_pooled.csv",
         ["source", "target", "rate_mean", "rate_spread", "n_cells"],
         [{"source": s, "target": t, "rate_mean": m, "rate_spread": sd, "n_cells": n}
          for (s, t), (m, sd, n) in sorted(cell.items())])
    wcsv("transferability_vs_hardness.csv",
         ["classifier", "rq1_asr", "as_source", "as_target"], hard)

    # ----------------------------------------------------------------- report
    if args.latex:
        print("% mean transfer rate by strategy")
        print(r"\begin{tabular}{lrrr}")
        print(r"\toprule")
        print(r"\textbf{Strategy} & \textbf{Bytes added} & \textbf{Mean} & \textbf{Median} \\")
        print(r"\midrule")
        for a, v in sorted(by_agent.items()):
            b = st.mean(bytes_by_agent[a]) if a in bytes_by_agent else float("nan")
            print(rf"{a.replace('_',chr(92)+'_')} & ${b:,.0f}$ & ${v['mean']:.3f}$ & ${v['median']:.3f}$ \\")
        print(r"\bottomrule"); print(r"\end{tabular}"); print()
        print("% attack difficulty vs example portability")
        print(r"\begin{tabular}{lrrr}")
        print(r"\toprule")
        print(r"\textbf{Classifier} & \textbf{Main-grid ASR} & \textbf{As source} & \textbf{As target} \\")
        print(r"\midrule")
        for h in sorted(hard, key=lambda x: x["rq1_asr"]):
            print(rf"{SHORT[h['classifier']]} & ${h['rq1_asr']:.3f}$ & "
                  rf"${h['as_source']:.3f}$ & ${h['as_target']:.3f}$ \\")
        print(r"\bottomrule"); print(r"\end{tabular}")
        return

    print("=== 1. transfer rate by AGENT (each dataset weighted equally) ===")
    print("  %-10s %5s %8s %8s %8s %8s %8s %10s" %
          ("agent", "n", "mean", "median", "std", "min", "max", "bytes+"))
    for a, v in sorted(by_agent.items()):
        b = st.mean(bytes_by_agent[a]) if a in bytes_by_agent else float("nan")
        line = ("  %-10s %5d %8.3f %8.3f %8.3f %8.3f %8.3f %10.0f" %
                (a, v["n"], v["mean"], v["median"], v["std"], v["min"], v["max"], b))
        if W and v["wmean"] is not None:
            line += "   (size-weighted %.3f)" % v["wmean"]
        print(line)

    print("\n=== 2. by DATASET ===")
    print("  %-22s %5s %8s %8s %8s" % ("dataset", "n", "mean", "median", "std"))
    for k in DATASETS:
        if k not in by_ds:
            continue
        v = by_ds[k]
        line = "  %-22s %5d %8.3f %8.3f %8.3f" % (k, v["n"], v["mean"], v["median"], v["std"])
        if W and v["wmean"] is not None:
            line += "   (size-weighted %.3f)" % v["wmean"]
        print(line)

    print("\n=== 3. pooled SOURCE -> TARGET matrix ===")
    print("  %-17s" % "source \\ target" + "".join("%9s" % SHORT[c] for c in CLASSIFIERS)
          + "%10s" % "src avg")
    for s in CLASSIFIERS:
        row = "".join("%9.3f" % cell[(s, t)][0] if (s, t) in cell else "%9s" % "--"
                      for t in CLASSIFIERS)
        print("  %-17s%s%10.3f" % (SHORT[s], row, src_avg[s]))
    print("  %-17s" % "tgt avg" + "".join("%9.3f" % tgt_avg[c] for c in CLASSIFIERS))

    print("\n=== 4. attack difficulty vs example portability ===")
    print("  %-17s %10s %11s %11s" % ("classifier", "Main-grid ASR", "as SOURCE", "as TARGET"))
    for h in sorted(hard, key=lambda x: x["rq1_asr"]):
        print("  %-17s %10.3f %11.3f %11.3f"
              % (h["classifier"], h["rq1_asr"], h["as_source"], h["as_target"]))
    if rho_src is not None:
        print("\n  Spearman rho(Main-grid ASR, as-source) = %+.3f" % rho_src)
        print("  Spearman rho(Main-grid ASR, as-target) = %+.3f" % rho_tgt)
        print("  n=%d classifiers -- indicative of a trend, NOT a significance test." % len(hard))

    print("\n  wrote 4 CSVs to %s/" % args.out_dir)


if __name__ == "__main__":
    main()
