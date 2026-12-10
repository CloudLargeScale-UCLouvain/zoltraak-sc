"""Plot the paper-run transferability matrices as heatmaps (one per
(dataset, agent) cell) and write a compact per-matrix CSV next to them.

Reads `results-summaries/transferability_agg.csv` and produces:
  - results-summaries/transferability/matrices.csv
        one block per (dataset, agent), ASCII-friendly 6x6 matrix for quick
        eyeballing.
  - results-summaries/transferability/heatmaps/<dataset>_<agent>.pdf
        per-matrix heatmap (magma colormap), annotated with mean +/- std.

Cells are `rate_mean` (mean transfer rate across 3 seeds), with the std
displayed below. Diagonals (source == target) are greyed out.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Viridis: CVD-safe across all three common types (deuteran-, protan-,
# tritanopia), perceptually uniform, grayscale-legible. Default choice
# for publication heatmaps. Swap to cmc.batlow or plt.cm.magma later
# if desired; no other code needs to change.
CMAP = plt.cm.viridis
# Luminance crossover for cell-text colour (white below, black above).
# Tuned for viridis, where the mid-green band starts around 0.5.
CMAP_TEXT_FLIP = 0.50

# Display order: same as the rest of the paper (HSC, Forta, CNN, ECA, GCN, GAT).
CLASSIFIERS = [
    ("HSC",   "opcode_histogram"),
    ("Forta", "forta_ngram"),
    ("CNN",   "cnn_bytecode"),
    ("ECA",   "eca_efficientnet"),
    ("GCN",   "gcn_cfg"),
    ("GAT",   "gat_cfg"),
]
DATASETS = [
    ("Phish-1", "phishing1_PhishingHook"),
    ("Phish-2", "phishing2_sizematched"),
    ("Rug",     "rug_pull"),
    ("Ponzi",   "ponzi"),
    ("Honey",   "honeypots_matched"),
]


def load_agg(path: Path) -> dict:
    """(dataset, agent, source, target) -> (mean, std, n_source_mean)."""
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["dataset"], r["agent"], r["source"], r["target"])] = (
            float(r["rate_mean"]),
            float(r["rate_std"]),
            float(r["n_source_mean"]),
        )
    return out


def matrix_for(agg: dict, dataset: str, agent: str):
    """Return (mean_matrix, std_matrix, n_source_matrix) as 6x6 arrays.

    Diagonal (source == target) is np.nan.
    Missing (src, tgt) cells also land as np.nan.
    """
    n = len(CLASSIFIERS)
    m = np.full((n, n), np.nan)
    s = np.full((n, n), np.nan)
    ns = np.full((n, n), np.nan)
    for i, (_, src) in enumerate(CLASSIFIERS):
        for j, (_, tgt) in enumerate(CLASSIFIERS):
            if src == tgt:
                continue
            v = agg.get((dataset, agent, src, tgt))
            if v is None:
                continue
            m[i, j], s[i, j], ns[i, j] = v
    return m, s, ns


def write_matrices_csv(agg: dict, out_path: Path) -> None:
    """Compact matrices dumped into a single CSV, one block per (dataset, agent).

    Easier to eyeball than the long agg CSV.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        for ds_lab, ds_key in DATASETS:
            for agent in ("mab_soft", "ga_soft"):
                m, s, ns = matrix_for(agg, ds_key, agent)
                if np.all(np.isnan(m)):
                    continue
                w.writerow([f"# dataset={ds_lab} ({ds_key})",
                            f"agent={agent}"])
                # n_source denominator context row
                n_src_valid = ns[~np.isnan(ns)]
                if n_src_valid.size:
                    w.writerow([
                        f"# n_source range: "
                        f"{int(n_src_valid.min())}–{int(n_src_valid.max())} "
                        f"(mean {n_src_valid.mean():.1f})"
                    ])
                # Header
                w.writerow(["source \\ target (mean%)"]
                           + [lab for lab, _ in CLASSIFIERS])
                for i, (src_lab, _) in enumerate(CLASSIFIERS):
                    row = [src_lab]
                    for j in range(len(CLASSIFIERS)):
                        if np.isnan(m[i, j]):
                            row.append("")
                        else:
                            row.append(f"{m[i, j]*100:.2f}")
                    w.writerow(row)
                # Std matrix
                w.writerow(["source \\ target (std pp)"]
                           + [lab for lab, _ in CLASSIFIERS])
                for i, (src_lab, _) in enumerate(CLASSIFIERS):
                    row = [src_lab]
                    for j in range(len(CLASSIFIERS)):
                        if np.isnan(s[i, j]):
                            row.append("")
                        else:
                            row.append(f"{s[i, j]*100:.2f}")
                    w.writerow(row)
                w.writerow([])
    print(f"Wrote {out_path}")


def plot_heatmap(
    m: np.ndarray, s: np.ndarray, ns: np.ndarray,
    out_path: Path,
) -> None:
    """Paper-ready single-panel heatmap sized for an ACM sigconf column.

    Target size: ~3.3 in wide (one column). No title (the LaTeX caption
    carries that), no footnote (n_source range goes in the caption too).
    Colorbar is compact on the right. Font sizes are tuned so the figure
    reads at 100% without requiring rescaling.
    """
    n = m.shape[0]
    labels = [lab for lab, _ in CLASSIFIERS]

    # ACM sigconf column width ~ 3.33 in; aim slightly under so latex
    # doesn't need to downscale. Height tuned so cells stay square.
    fig, ax = plt.subplots(figsize=(3.25, 3.05))
    display = np.ma.masked_invalid(m)
    im = ax.imshow(display, cmap=CMAP, vmin=0.0, vmax=1.0, aspect="equal")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Target", fontsize=8)
    ax.set_ylabel("Source", fontsize=8)
    ax.tick_params(axis="both", length=0, pad=1.5)
    # Move x-tick labels above for a cleaner paper layout (source on left,
    # target on top). Comment out if you prefer bottom.
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelbottom=False, labeltop=True)

    # Annotate cells: mean on top line, +/-std below. Text colour flips on
    # the magma colormap at luminance ~0.55.
    for i in range(n):
        for j in range(n):
            if np.isnan(m[i, j]):
                ax.text(j, i, "—", ha="center", va="center",
                        color="0.55", fontsize=7.0)
                continue
            v = m[i, j]
            txt_color = "white" if v < CMAP_TEXT_FLIP else "black"
            if not np.isnan(s[i, j]) and s[i, j] > 0:
                ax.text(j, i - 0.14, f"{v*100:.1f}",
                        ha="center", va="center",
                        color=txt_color, fontsize=7.0)
                ax.text(j, i + 0.22, f"±{s[i, j]*100:.1f}",
                        ha="center", va="center",
                        color=txt_color, fontsize=5.5)
            else:
                ax.text(j, i, f"{v*100:.1f}",
                        ha="center", va="center",
                        color=txt_color, fontsize=7.0)

    cbar = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.03, aspect=18)
    cbar.ax.tick_params(labelsize=6.5, length=0, pad=1)
    cbar.set_label("Transfer rate", fontsize=7.5, labelpad=3)

    # Tight borders, no outer padding
    fig.tight_layout(pad=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_pair_heatmap(
    mats: dict,
    out_path: Path,
) -> None:
    """Two-panel figure: MAB left, GA-soft right, shared colorbar, y labels
    only on the left panel.

    `mats` must contain keys 'mab_soft' and 'ga_soft', each mapping to a
    tuple `(m, s, ns)` returned by `matrix_for`. Sized for one ACM
    `sigconf` column (~3.33 in wide); both panels share the y axis.
    """
    n = len(CLASSIFIERS)
    labels = [lab for lab, _ in CLASSIFIERS]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(3.35, 2.10),
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.12},
    )
    # Fixed colour range across both panels so the colormap is comparable.
    im = None
    for ax, agent in zip(axes, ("mab_soft", "ga_soft")):
        m, s, ns = mats[agent]
        display = np.ma.masked_invalid(m)
        im = ax.imshow(display, cmap=CMAP, vmin=0.0, vmax=1.0, aspect="equal")

        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, fontsize=5.5)
        ax.tick_params(axis="x", length=0, pad=1, labelbottom=False,
                       labeltop=True)
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Target", fontsize=6.0, labelpad=3)

        ax.set_title("MAB" if agent == "mab_soft" else "GA-soft",
                     fontsize=7.0, pad=12)

        # Annotate cells (mean + small std)
        for i in range(n):
            for j in range(n):
                if np.isnan(m[i, j]):
                    ax.text(j, i, "—", ha="center", va="center",
                            color="0.55", fontsize=5.0)
                    continue
                v = m[i, j]
                txt = "white" if v < CMAP_TEXT_FLIP else "black"
                if not np.isnan(s[i, j]) and s[i, j] > 0:
                    ax.text(j, i - 0.14, f"{v*100:.1f}",
                            ha="center", va="center",
                            color=txt, fontsize=5.0)
                    ax.text(j, i + 0.22, f"±{s[i, j]*100:.1f}",
                            ha="center", va="center",
                            color=txt, fontsize=3.8)
                else:
                    ax.text(j, i, f"{v*100:.1f}",
                            ha="center", va="center",
                            color=txt, fontsize=5.0)

    # Left panel carries y labels + ylabel; right panel is y-hidden.
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels(labels, fontsize=5.5)
    axes[0].tick_params(axis="y", length=0, pad=1)
    axes[0].set_ylabel("Source", fontsize=6.0, labelpad=3)
    axes[1].set_yticks(range(n))
    axes[1].set_yticklabels([])
    axes[1].tick_params(axis="y", length=0)

    # Shared colorbar on the right, spanning both panels.
    cbar = fig.colorbar(
        im, ax=axes, shrink=0.82, pad=0.015, aspect=22, fraction=0.045,
    )
    cbar.ax.tick_params(labelsize=5.0, length=0, pad=1)
    cbar.set_label("Transfer rate", fontsize=6.0, labelpad=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parent.parent
    ap.add_argument(
        "--agg",
        type=Path,
        default=repo_root / "results-summaries" / "transferability_agg.csv",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results-summaries" / "transferability",
    )
    args = ap.parse_args()

    agg = load_agg(args.agg)

    # Compact matrices CSV
    write_matrices_csv(agg, args.out_dir / "matrices.csv")

    # Per-(dataset, agent) heatmap PDFs (single-panel)
    for _, ds_key in DATASETS:
        for agent in ("mab_soft", "ga_soft"):
            m, s, ns = matrix_for(agg, ds_key, agent)
            if np.all(np.isnan(m)):
                print(f"  [skip] no data for {ds_key} / {agent}")
                continue
            out = args.out_dir / "heatmaps" / f"{ds_key}_{agent}.pdf"
            plot_heatmap(m, s, ns, out)

    # Paired heatmaps: MAB + GA-soft side-by-side per dataset, shared
    # colorbar, y labels only on left panel.
    for _, ds_key in DATASETS:
        mats = {
            agent: matrix_for(agg, ds_key, agent)
            for agent in ("mab_soft", "ga_soft")
        }
        if all(np.all(np.isnan(m)) for (m, _, _) in mats.values()):
            print(f"  [skip] no paired data for {ds_key}")
            continue
        out = args.out_dir / "heatmaps" / f"{ds_key}_pair.pdf"
        plot_pair_heatmap(mats, out)


if __name__ == "__main__":
    main()
