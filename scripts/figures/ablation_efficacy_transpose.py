"""Two-panel single-transform efficacy heatmap.

Main panel: single-transform ASR per (classifier, transform), mean over tasks,
columns in descending mean ASR. Summary panel: "mean ASR" (column mean of the
main panel) and "filter-pass" (share of candidates that pass the behavior
filter). Viridis over 0-100, black/white ink flip at 44. --aspect square|wide
sets the cell box.

Needs: results-summaries/ablation/single_map.txt (written by scripts/ablation/abl_aoi.sh)
and results-summaries/ablation/runs.csv (written by scripts/ablation/collect_runs.py).

Usage (from the repository root):
  python scripts/figures/ablation_efficacy_transpose.py \
      --map results-summaries/ablation/single_map.txt --runs results-summaries/ablation/runs.csv \
      --out figures/ablation-efficacy-transpose.pdf --aspect square
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

CLF = [("opcode_histogram", "HSC"), ("forta_ngram", "Forta"), ("cnn_bytecode", "CNN"),
       ("eca_efficientnet", "ECA"), ("gcn_cfg", "GCN"), ("gat_cfg", "GAT")]
INK_FLIP = 44          # matches the reference figure exactly


def load(mappath, runspath):
    runs = {r["run_dir"]: r for r in csv.DictReader(open(runspath))}
    asr, pas = {}, defaultdict(list)
    for line in open(mappath):
        f = line.split()
        if len(f) != 5 or f[3] not in ("single", "aoi"):
            continue
        s = runs[f[0]]
        ds = f[1]
        asr[(ds, f[2], f[4])] = float(s["evasion_rate"])
        q = int(s["total_queries"])
        rej = int(s["n_gate_reject"])
        if q + rej > 0:
            pas[f[4]].append(q / (q + rej))
    return asr, pas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--runs", default="results-summaries/ablation/runs.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aspect", choices=["square", "wide"], default="square")
    a = ap.parse_args()

    asr, pas = load(a.map, a.runs)
    datasets = sorted({k[0] for k in asr})
    transforms = sorted({k[2] for k in asr})

    # cell = mean over tasks; column order = descending mean ASR across classifiers
    M = np.full((len(CLF), len(transforms)), np.nan)
    for j, t in enumerate(transforms):
        for i, (c, _) in enumerate(CLF):
            v = [asr[(d, c, t)] for d in datasets if (d, c, t) in asr]
            if v:
                M[i, j] = float(np.mean(v))
    order = np.argsort(-np.nanmean(M, axis=0))
    transforms = [transforms[k] for k in order]
    M = M[:, order]

    mean_asr = np.nanmean(M, axis=0)
    filt = np.array([np.mean(pas[t]) if pas.get(t) else np.nan for t in transforms])
    S = np.vstack([mean_asr, filt])

    main_v = np.rint(M * 100).astype(int)
    summ_v = np.rint(S * 100).astype(int)

    # Reference geometry: fig 12.65x9.79, ax_main 0.690x0.49127 over 12x6 cells
    # -> 0.727 x 0.802 in per cell. "wide" keeps width, shortens the cell.
    cw = 0.690 * 12.65 / 12
    ch = 0.49127 * 9.79 / 6 if a.aspect == "square" else 0.49127 * 9.79 / 6 * 0.72
    if a.aspect == "square":
        ch = cw                      # true square
    nrow, ncol = len(CLF), len(transforms)
    grid_w, grid_h = cw * ncol, ch * nrow
    summ_h = ch * len(S)
    # gap must clear the main panel's xlabel, which is drawn BETWEEN the panels;
    # top/right must clear the 45-degree headers, whose longest label
    # ("sensitive_dilution") overhangs the last column to the upper right.
    left, right, top, bot, gap, cbar_w = 2.34, 2.55, 2.60, 1.30, 0.78, 0.245
    figw = left + grid_w + right
    figh = bot + summ_h + gap + grid_h + top

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white",
                         "axes.facecolor": "white"})
    fig = plt.figure(figsize=(figw, figh), dpi=100)
    axm = fig.add_axes([left / figw, (bot + summ_h + gap) / figh, grid_w / figw, grid_h / figh])
    axs = fig.add_axes([left / figw, bot / figh, grid_w / figw, summ_h / figh])
    cax = fig.add_axes([(left + grid_w + 0.30) / figw, (bot + 0.35) / figh,
                        cbar_w / figw, (grid_h + summ_h + gap - 0.70) / figh])

    norm, cmap = Normalize(vmin=0, vmax=100), plt.get_cmap("viridis")
    im = axm.imshow(main_v, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    axs.imshow(summ_v, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    for ax, vals in ((axm, main_v), (axs, summ_v)):
        for r in range(vals.shape[0]):
            for c in range(vals.shape[1]):
                ax.text(c, r, str(int(vals[r, c])), ha="center", va="center",
                        fontsize=17.5, color="black" if vals[r, c] >= INK_FLIP else "white")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(3)

    axm.set_xticks(np.arange(ncol), [t.lower() for t in transforms])
    axm.xaxis.tick_top()
    axm.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False,
                    labelsize=18, pad=8)
    plt.setp(axm.get_xticklabels(), rotation=45, ha="left", rotation_mode="anchor")
    axm.set_yticks(np.arange(nrow), [l for _, l in CLF])
    axm.tick_params(axis="y", labelsize=20, pad=6)
    axm.set_xlabel("single-transform ASR (%)", fontsize=22, labelpad=5.5)

    axs.set_xticks(np.arange(ncol)); axs.set_xticklabels([])
    axs.tick_params(axis="x", top=False, bottom=False)
    axs.set_yticks(np.arange(2), ["mean ASR", "filter-pass"])
    axs.tick_params(axis="y", labelsize=20, pad=6)
    axs.set_xlabel("rate (%)", fontsize=22, labelpad=16)

    cb = fig.colorbar(im, cax=cax, ticks=np.arange(0, 101, 20))
    cb.ax.tick_params(labelsize=22, length=0, pad=3)
    cb.outline.set_edgecolor("black"); cb.outline.set_linewidth(3)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    # Crop to content. The fixed margins above exist only so the 45-degree
    # headers and the between-panel xlabel never clip; without a tight bbox they
    # would also ship as dead white space on every side.
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), facecolor="white", dpi=150,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out} [{figw:.2f} x {figh:.2f} in, cell {cw:.3f} x {ch:.3f}, aspect={a.aspect}]")
    print(f"  tasks averaged ({len(datasets)}): {', '.join(datasets)}")
    print(f"  column order by mean ASR: {', '.join(t.lower() for t in transforms)}")


if __name__ == "__main__":
    main()
