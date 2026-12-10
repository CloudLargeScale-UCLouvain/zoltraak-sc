"""Single-transform efficacy, one heatmap panel per task.

Rows are the 12 transforms in the ablation order, columns the six classifiers, one panel per task, viridis 0-100.
Values are read from runs.csv through the single-transform map (rows with mode "single").

Needs: results-summaries/ablation/single_map.txt (written by scripts/ablation/abl_aoi.sh)
and results-summaries/ablation/runs.csv (written by scripts/ablation/collect_runs.py).

Usage (from the repository root):
  python scripts/figures/ablation_efficacy_pertask.py \
      --map results-summaries/ablation/single_map.txt --runs results-summaries/ablation/runs.csv \
      --out figures/ablation-efficacy-pertask.pdf
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

TRANSFORMS = ["LIVE_NOPS", "BYTE_MIMICRY", "ADD_REWRITE", "OPCODE_MIMICRY",
              "PUSH_POP_PADDING", "FAKE_BRANCH", "JUMPDEST_SCATTER", "PUSH_EXTEND",
              "JUMP_SPLIT", "SENSITIVE_DILUTION", "SELECTOR_SPLIT", "SENSITIVE_GUARD"]
CLF = [("opcode_histogram", "HSC"), ("forta_ngram", "Forta"), ("cnn_bytecode", "CNN"),
       ("eca_efficientnet", "ECA"), ("gcn_cfg", "GCN"), ("gat_cfg", "GAT")]
TASKS = [("phishing1", "Phishing-1"), ("rug_pull", "Rug-pull"),
         ("honeypots", "Honeypot"), ("ponzi", "Ponzi"),
         ("phishing2", "Phishing-2")]
INK_FLIP = 44


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--runs", default="results-summaries/ablation/runs.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = {r["run_dir"]: float(r["evasion_rate"]) for r in csv.DictReader(open(a.runs))}
    asr = {}
    for line in open(a.map):
        d, ds, clf, mode, t = line.split()
        if mode == "single":
            asr[(ds, clf, t)] = runs[d]

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    tasks = [(ds, title) for ds, title in TASKS if any(k[0] == ds for k in asr)]   # tasks with runs
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.22, 3.2), squeeze=False)
    axes = axes[0]
    norm, cmap = Normalize(vmin=0, vmax=100), plt.get_cmap("viridis")
    for k, (ax, (ds, title)) in enumerate(zip(axes, tasks)):
        v = np.array([[round(100 * asr[(ds, c, t)]) if (ds, c, t) in asr else np.nan
                       for c, _ in CLF] for t in TRANSFORMS])
        im = ax.imshow(v, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        for r in range(v.shape[0]):
            for c in range(v.shape[1]):
                if np.isnan(v[r, c]):
                    continue
                ax.text(c, r, str(int(v[r, c])), ha="center", va="center", fontsize=4.5,
                        color="black" if v[r, c] >= INK_FLIP else "white")
        ax.set_title(title, fontsize=7, pad=22)
        ax.set_xticks(np.arange(len(CLF)), [l for _, l in CLF])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=5.5, pad=1)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="left", rotation_mode="anchor")
        ax.set_yticks(np.arange(len(TRANSFORMS)), [t.lower() for t in TRANSFORMS] if k == 0 else [])
        for sp in ax.spines.values():
            sp.set_linewidth(1)
    fig.subplots_adjust(left=0.2, right=0.88, top=0.8, bottom=0.03, wspace=0.08)
    cax = fig.add_axes([0.9, 0.03, 0.015, 0.77])
    cb = fig.colorbar(im, cax=cax, ticks=np.arange(0, 101, 20))
    cb.ax.tick_params(labelsize=6, length=0)
    cb.set_label("single-transform ASR (%)", fontsize=6.5)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
