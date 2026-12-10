"""Render paper tables (RQ1 ASR, RQ2 cost, RQ2 bloat) from asr_agg.csv.

Writes LaTeX blocks to stdout, each surrounded by a `% tab:<label>` comment
so you can find them. Numbers are computed, not hard-coded — re-run
whenever the aggregate CSV changes.

Precision rules:
  - ASR (tab:evasion): 2 decimals; mean == 1.0 rendered as "100"; std
    omitted when std == 0; safeguard against rounding <1.0 up to 100.00.
  - Queries (tab:cost, tab:cost-per-task): 2 decimals on mean and std;
    superscript omitted when std == 0.
  - Bytes (tab:bloat, tab:bloat-per-task): integer with thousand
    separators; std included, superscript omitted when std rounds to 0.

Semantics:
  - tab:cost, tab:bloat: mean^std ACROSS the 5 tasks of the per-cell
    queries_mean / bloat_mean.
  - tab:cost-per-task, tab:bloat-per-task (appendix): per (task, strategy,
    classifier) with mean^std ACROSS the 3 seeds.

Usage:
  python scripts/render_paper_tables.py                     # all five
  python scripts/render_paper_tables.py --only evasion
  python scripts/render_paper_tables.py --only cost-per-task
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

TASKS = [
    ("Phish-1", "phishing1_PhishingHook"),
    ("Phish-2", "phishing2_sizematched"),
    ("Rug",     "rug_pull"),
    ("Ponzi",   "ponzi"),
    ("Honey",   "honeypots_matched"),
]
CLASSIFIERS = [
    ("HSC",   "opcode_histogram"),
    ("Forta", "forta_ngram"),
    ("CNN",   "cnn_bytecode"),
    ("ECA",   "eca_efficientnet"),
    ("GCN",   "gcn_cfg"),
    ("GAT",   "gat_cfg"),
]
STRATEGIES = [
    ("Random",  "random_soft"),
    ("MAB",     "mab_soft"),
    ("GA-soft", "ga_soft"),
    ("GA-hard", "ga_hard"),
]


def load(path: Path) -> dict:
    d = {}
    for r in csv.DictReader(open(path)):
        d[(r["dataset"], r["classifier"], r["agent"])] = {
            "asr_mean":      float(r["asr_mean"]),
            "asr_std":       float(r["asr_std"]),
            "queries_mean":  float(r["queries_mean"]),
            "queries_std":   float(r["queries_std"]),
            "bloat_mean":    float(r["bloat_mean"]),
            "bloat_std":     float(r["bloat_std"]),
        }
    return d


# ---------- formatting helpers ----------

def _fmt_pct_mean(mean: float) -> str:
    """ASR mean: 100 / 99.8 / 99.98 (adds decimals only to avoid a false 100).

    One decimal: the smallest attack set is n=67, where a single sample is
    1.49pp, so a second decimal would be below the resolution of the data.
    Exact 100% still prints as "100"; a value just under 100 gains decimals
    rather than rounding up to it.
    """
    if mean == 1.0:
        return "100"
    m_pp = mean * 100
    s = f"{m_pp:.1f}"
    if s == "100.0":
        s = f"{m_pp:.2f}"
        if s == "100.00":
            s = f"{m_pp:.3f}"
    return s


def _fmt_pct_std(std: float) -> str | None:
    if std == 0.0:
        return None
    s_pp = std * 100
    s = f"{s_pp:.1f}"
    if s == "0.0":
        s = f"{s_pp:.2f}"
        if s == "0.00":
            s = f"{s_pp:.3f}"
    return s


def _fmt_num_2dec(v: float) -> str:
    """Small number (queries) with 2 decimals."""
    return f"{v:.2f}"


def _fmt_num_std_2dec(v: float) -> str | None:
    if v == 0.0:
        return None
    return f"{v:.2f}"


def _fmt_int_commas(v: float) -> str:
    """Integer with LaTeX-safe thousand separator ({,} avoids math-mode spacing)."""
    n = int(round(v))
    raw = f"{n:,}"
    return raw.replace(",", "{,}")


def _fmt_int_std(v: float) -> str | None:
    """Integer std; None if it rounds to zero."""
    if int(round(v)) == 0:
        return None
    return _fmt_int_commas(v)


# ---------- tab:evasion (RQ1 ASR) ----------

def render_evasion(data: dict) -> str:
    out = [
        fr"% tab:evasion --- RQ1 ASR, {len(STRATEGIES)} strategies x 6 classifiers x 5 tasks",
        r"\begin{table}[h]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular}{ll llllll}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Strategy} & \textbf{HSC} & \textbf{Forta} & \textbf{CNN} & \textbf{ECA} & \textbf{GCN} & \textbf{GAT} \\",
        r"\midrule",
    ]
    for i, (t_lab, t_key) in enumerate(TASKS):
        best = {}
        for _, c_key in CLASSIFIERS:
            vals = [round(data[(t_key, c_key, s_key)]["asr_mean"] * 100, 1)
                    for _, s_key in STRATEGIES]
            best[c_key] = max(vals)
        for j, (s_lab, s_key) in enumerate(STRATEGIES):
            first = fr"\multirow{{{len(STRATEGIES)}}}{{*}}{{{t_lab}}}" if j == 0 else ""
            cells = []
            for _, c_key in CLASSIFIERS:
                d = data[(t_key, c_key, s_key)]
                m_str = _fmt_pct_mean(d["asr_mean"])
                s_str = _fmt_pct_std(d["asr_std"])
                body = m_str if s_str is None else f"{m_str}^{{{s_str}}}"
                is_best = round(d["asr_mean"] * 100, 1) == best[c_key]
                tok = f"$\\mathbf{{{body}}}$" if is_best else f"${body}$"
                cells.append(tok)
            out.append(f"{first} & {s_lab} & " + " & ".join(cells) + r" \\")
        if i < len(TASKS) - 1:
            out.append(r"\midrule")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{ASR (\%), $T{=}30$, GA $p{=}30$. Cells: $\mathit{mean}^{\,\mathit{std}}$ over 3 seeds; superscript omitted when std $= 0$. Bold: best per (task, classifier).}",
        r"\label{tab:evasion}",
        r"\end{table}",
    ]
    return "\n".join(out)


# ---------- tab:cost (RQ2 queries) ----------

def _per_cell_aggregate(data: dict, key: str) -> dict:
    """For each (strategy, classifier), compute mean & sample-std of the
    per-task value from `asr_agg.csv`. Returns {(strat, clf): (mean, std)}."""
    agg = {}
    for _, s_key in STRATEGIES:
        for _, c_key in CLASSIFIERS:
            vals = [data[(t_key, c_key, s_key)][key] for _, t_key in TASKS]
            agg[(s_key, c_key)] = (
                statistics.mean(vals),
                statistics.stdev(vals) if len(vals) >= 2 else 0.0,
            )
    return agg


def _per_cell_range(data: dict, key: str, scale: float = 1.0) -> dict:
    """For each (strategy, classifier), the min--max of the per-task value.

    tab:cost and tab:bloat report a range, not mean^std: the five tasks differ
    by an order of magnitude (MAB queries span 4--242), so a mean with a std of
    comparable size would hide exactly the spread the table exists to show.
    `scale` converts units (bytes -> KB).
    """
    agg = {}
    for _, s_key in STRATEGIES:
        for _, c_key in CLASSIFIERS:
            vals = [data[(t_key, c_key, s_key)][key] / scale for _, t_key in TASKS]
            agg[(s_key, c_key)] = (min(vals), max(vals))
    return agg


def render_cost(data: dict) -> str:
    agg = _per_cell_range(data, "queries_mean")
    out = [
        r"% tab:cost --- RQ2 queries per sample, min--max across 5 tasks",
        r"\begin{table}[h]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l cccccc}",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{HSC} & \textbf{Forta} & \textbf{CNN} & \textbf{ECA} & \textbf{GCN} & \textbf{GAT} \\",
        r"\midrule",
    ]
    for s_lab, s_key in STRATEGIES:
        cells = []
        for _, c_key in CLASSIFIERS:
            lo, hi = agg[(s_key, c_key)]
            cells.append(f"${lo:.0f}$--${hi:.0f}$")
        out.append(f"{s_lab:8s} & " + " & ".join(cells) + r" \\")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Classifier queries per sample, min--max across the 5 tasks. GA spends $p{=}30$ queries per step, capped at $500$.}",
        r"\label{tab:cost}",
        r"\end{table}",
    ]
    return "\n".join(out)


# ---------- tab:bloat (RQ2 bytes added) ----------

def render_bloat(data: dict) -> str:
    agg = _per_cell_range(data, "bloat_mean", scale=1024.0)   # bytes -> KB
    out = [
        r"% tab:bloat --- RQ2 KB added, min--max across 5 tasks",
        r"\begin{table}[h]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l cccccc}",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{HSC} & \textbf{Forta} & \textbf{CNN} & \textbf{ECA} & \textbf{GCN} & \textbf{GAT} \\",
        r"\midrule",
    ]
    for s_lab, s_key in STRATEGIES:
        cells = []
        for _, c_key in CLASSIFIERS:
            lo, hi = agg[(s_key, c_key)]
            cells.append(f"${lo:.0f}$--${hi:.0f}$")
        out.append(f"{s_lab:8s} & " + " & ".join(cells) + r" \\")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Bytes added to evasive samples (KB), min--max across the 5 tasks. EIP-170 caps bytecode at 24\,KB.}",
        r"\label{tab:bloat}",
        r"\end{table}",
    ]
    return "\n".join(out)


# ---------- appendix: per-task cost / bloat ----------

def _render_per_task(
    data: dict,
    mean_key: str,
    std_key: str,
    fmt_mean,
    fmt_std,
    caption: str,
    label: str,
    tabcolsep: str = "2.5pt",
) -> str:
    """Per-task strategies×6 block per dataset, same shape as tab:evasion."""
    out = [
        f"% {label} --- RQ2 per-task, $mean^{{std}}$ over 3 seeds",
        r"\begin{table}[h]",
        r"\centering",
        r"\footnotesize",
        fr"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular}{ll llllll}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Strategy} & \textbf{HSC} & \textbf{Forta} & \textbf{CNN} & \textbf{ECA} & \textbf{GCN} & \textbf{GAT} \\",
        r"\midrule",
    ]
    for i, (t_lab, t_key) in enumerate(TASKS):
        for j, (s_lab, s_key) in enumerate(STRATEGIES):
            first = fr"\multirow{{{len(STRATEGIES)}}}{{*}}{{{t_lab}}}" if j == 0 else ""
            cells = []
            for _, c_key in CLASSIFIERS:
                d = data[(t_key, c_key, s_key)]
                m_str = fmt_mean(d[mean_key])
                s_str = fmt_std(d[std_key])
                body = m_str if s_str is None else f"{m_str}^{{{s_str}}}"
                cells.append(f"${body}$")
            out.append(f"{first} & {s_lab} & " + " & ".join(cells) + r" \\")
        if i < len(TASKS) - 1:
            out.append(r"\midrule")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        fr"\caption{{{caption}}}",
        fr"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(out)


def render_cost_per_task(data: dict) -> str:
    return _render_per_task(
        data,
        mean_key="queries_mean",
        std_key="queries_std",
        fmt_mean=_fmt_num_2dec,
        fmt_std=_fmt_num_std_2dec,
        caption=(
            r"Classifier queries per sample per (task, strategy, classifier), "
            r"$\mathit{mean}^{\,\mathit{std}}$ over 3 seeds; superscript omitted "
            r"when std $= 0$."
        ),
        label="tab:cost-per-task",
    )


def render_bloat_per_task(data: dict) -> str:
    return _render_per_task(
        data,
        mean_key="bloat_mean",
        std_key="bloat_std",
        fmt_mean=_fmt_int_commas,
        fmt_std=_fmt_int_std,
        caption=(
            r"Bytes added to evasive samples per (task, strategy, classifier), "
            r"$\mathit{mean}^{\,\mathit{std}}$ over 3 seeds; superscript omitted "
            r"when std rounds to $0$."
        ),
        label="tab:bloat-per-task",
        tabcolsep="2pt",
    )


# ---------- tab:classifier-perf (§4 methodology) ----------

# Full dataset labels for the classifier-performance table (matches the
# current methodology table: "Phishing-1" etc., not the short "Phish-1"
# used in RQ1/RQ2).
PERF_TASKS = [
    ("Phishing-1", "phishing1_PhishingHook"),
    ("Phishing-2", "phishing2_sizematched"),
    ("Rug Pull",   "rug_pull"),
    ("Ponzi",      "ponzi"),
    ("Honeypot",   "honeypots_matched"),
]


def _fmt_pct2(v: float) -> str:
    """94.30 format: percentage with 2 decimals, no trailing % symbol."""
    return f"{v * 100:.2f}"


def _precision_from_recall_f1(recall: float, f1: float) -> float:
    """Recover precision from recall and F1:  P = F1 * R / (2R - F1)."""
    denom = 2.0 * recall - f1
    if denom <= 0:
        raise ValueError(f"cannot solve precision from R={recall}, F1={f1}")
    return f1 * recall / denom


def _load_metrics(models_root: Path) -> dict:
    """{(dataset, classifier): {accuracy, precision, recall, f1}}.

    CNN and ECA metrics.json omit test_precision/test_recall; they store
    `correct_malicious` / `total_malicious` (=> recall) and test_f1 (=>
    precision via the F1 identity).
    """
    out = {}
    for _, ds_key in PERF_TASKS:
        for _, clf_key in CLASSIFIERS:
            p = models_root / ds_key / clf_key / "metrics.json"
            if not p.exists():
                raise FileNotFoundError(p)
            with p.open() as f:
                m = json.load(f)
            acc = m["test_accuracy"]
            f1 = m["test_f1"]
            if "test_recall" in m and "test_precision" in m:
                rec = m["test_recall"]
                prec = m["test_precision"]
            else:
                # Fallback for classifiers that don't emit prec/rec directly
                # (currently cnn_bytecode and eca_efficientnet).
                rec = m["correct_malicious"] / m["total_malicious"]
                prec = _precision_from_recall_f1(rec, f1)
            out[(ds_key, clf_key)] = {
                "acc":  acc,
                "prec": prec,
                "rec":  rec,
                "f1":   f1,
            }
    return out


def render_classifier_perf(models_root: Path) -> str:
    data = _load_metrics(models_root)
    out = [
        r"% tab:classifier-perf --- §4 methodology, trained-model "
        r"performance on unperturbed test set",
        r"\begin{table}[h]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular}{ll cccccc}",
        r"\toprule",
        r"\textbf{Task} & & \textbf{HSC} & \textbf{Forta} & \textbf{CNN} "
        r"& \textbf{ECA} & \textbf{GCN} & \textbf{GAT} \\",
        r"\midrule",
    ]
    metric_rows = [
        ("Acc",   "acc"),
        ("Prec.", "prec"),
        ("Rec.",  "rec"),
        ("F1",    "f1"),
    ]
    for i, (t_lab, t_key) in enumerate(PERF_TASKS):
        for j, (m_lab, m_key) in enumerate(metric_rows):
            first = fr"\multirow{{{len(metric_rows)}}}{{*}}{{{t_lab}}}" if j == 0 else ""
            cells = [
                _fmt_pct2(data[(t_key, c_key)][m_key])
                for _, c_key in CLASSIFIERS
            ]
            # Keep alignment consistent with the current draft (two spaces
            # after Prec./Rec. to match .tex whitespace).
            pad = "  " if m_lab in ("Prec.", "Rec.") else " "
            out.append(f"{first} & {m_lab}{pad} & " + " & ".join(cells) + r" \\")
        if i < len(PERF_TASKS) - 1:
            out.append(r"\midrule")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Classifier performance (\%) on the unperturbed test set "
        r"(malicious as positive class).",
        r"Acc: accuracy; Prec.: precision; Rec.: recall; F1: harmonic mean.}",
        r"\label{tab:classifier-perf}",
        r"\end{table}",
    ]
    return "\n".join(out)


# ---------- appendix: failure modes (tab:failure-modes-*) ----------

# failure_modes.csv keys agents as (agent, hard_label); map to paper strategies.
FM_STRATEGIES = [
    ("Random",  ("random", "0")),
    ("MAB",     ("mab",    "0")),
    ("GA-soft", ("ga",     "0")),
    ("GA-hard", ("ga",     "1")),
]
# (csv column, printed header) for the two orthogonal taxonomies.
FM_BUDGET = [("size_limited", "Size"), ("query_limited", "Query"),
             ("other_limited", "Stalled")]
FM_TRAJ = [("immovable", "Immov."), ("plateau", "Plat."),
           ("decline", "Decl."), ("near_miss", "Near")]


def _load_failure_modes(path: Path) -> dict:
    """{(dataset, classifier, agent, hard_label, seed): raw counts}.

    Reads the per-seed CSV. Percentages that pool several cells must be formed
    per seed and only then averaged across seeds -- averaging the per-cell
    percentages, or pooling their stds in quadrature, is not the same statistic
    and yields impossible values (e.g. a cell that is always 100% acquiring a
    non-zero std).
    """
    out = {}
    for r in csv.DictReader(open(path)):
        key = (r["dataset"], r["classifier"], r["agent"], r["hard_label"],
               int(r["seed"]))
        out[key] = {k: float(v) for k, v in r.items()
                    if k not in ("dataset", "classifier", "agent",
                                 "hard_label", "seed")}
    return out


def _fm_seeds(fm: dict) -> list:
    return sorted({k[4] for k in fm})


def _fm_pool(fm: dict, strat_key, datasets, classifiers, seeds) -> dict:
    """Per-seed pooled totals over the given cells: {field: [v_seed1, ...]}."""
    agent, hard = strat_key
    fields = ("fail",) + tuple(f for f, _ in FM_BUDGET + FM_TRAJ)
    return {
        field: [sum(fm[(d, c, agent, hard, s)][field]
                    for d in datasets for c in classifiers)
                for s in seeds]
        for field in fields
    }


def _fm_mean_std(vals: list) -> tuple:
    return (statistics.mean(vals),
            statistics.stdev(vals) if len(vals) >= 2 else 0.0)


def _fm_fail_cell(fails: list) -> str:
    m, s = _fm_mean_std(fails)
    return f"${m:.0f}$" if round(s, 1) == 0.0 else f"${m:.0f}^{{{s:.1f}}}$"


def _fm_pct_cell(counts: list, fails: list) -> str:
    """mean^std of the per-seed percentage-of-Fail; '---' if never any failure."""
    pcts = [c / f * 100 for c, f in zip(counts, fails) if f > 0]
    if not pcts:
        return "---"
    m, s = _fm_mean_std(pcts)
    return f"${m:.1f}$" if round(s, 1) == 0.0 else f"${m:.1f}^{{{s:.1f}}}$"


def render_failure_modes(fm_csv: Path) -> str:
    fm = _load_failure_modes(fm_csv)
    seeds = _fm_seeds(fm)
    ds_keys = [k for _, k in TASKS]
    clf_keys = [k for _, k in CLASSIFIERS]

    out = [
        r"% tab:failure-modes-summary --- App E, per optimizer over all 30 cells",
        r"\begin{table}[!t]",
        r"\caption{Failure modes per optimizer, aggregated across the 30 "
        r"(dataset, classifier) cells; $\mathit{mean}^{\,\mathit{std}}$ over 3 "
        r"seeds. Budget and trajectory tags are independent; each group sums to "
        r"$100\%$ up to rounding.}",
        r"\label{tab:failure-modes-summary}",
        r"",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l l | lll | llll}",
        r"\toprule",
        r" & & \multicolumn{3}{c|}{\textbf{Budget (\%)}} & "
        r"\multicolumn{4}{c}{\textbf{Trajectory (\%)}} \\",
        r"\textbf{Opt.} & \textbf{Fail} & \textbf{Size} & \textbf{Query} & "
        r"\textbf{Stalled} & \textbf{Immov.} & \textbf{Plat.} & \textbf{Decl.} "
        r"& \textbf{Near} \\",
        r"\midrule",
    ]
    for s_lab, s_key in FM_STRATEGIES:
        t = _fm_pool(fm, s_key, ds_keys, clf_keys, seeds)
        cells = [_fm_pct_cell(t[f], t["fail"]) for f, _ in FM_BUDGET + FM_TRAJ]
        out.append(f"{s_lab:8s} & {_fm_fail_cell(t['fail'])} & "
                   + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
            r"% tab:failure-modes-per-cell --- App E, per (classifier, optimizer)",
            r"\begin{table}[!t]",
            r"\caption{Budget-reason breakdown per (classifier, optimizer), "
            r"aggregated across the 5 datasets; $\mathit{mean}^{\,\mathit{std}}$ "
            r"over 3 seeds. Percentages are of \emph{Fail}; \emph{Size}, "
            r"\emph{Query}, \emph{Stalled} are mutually exclusive and sum to "
            r"$100\%$.}",
            r"\label{tab:failure-modes-per-cell}",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{ll l | lll}",
            r"\toprule",
            r" & & & \multicolumn{3}{c}{\textbf{Budget (\%)}} \\",
            r"\textbf{Clf.} & \textbf{Opt.} & \textbf{Fail} & \textbf{Size} & "
            r"\textbf{Query} & \textbf{Stalled} \\",
            r"\midrule"]
    for i, (c_lab, c_key) in enumerate(CLASSIFIERS):
        for j, (s_lab, s_key) in enumerate(FM_STRATEGIES):
            first = fr"\multirow{{{len(FM_STRATEGIES)}}}{{*}}{{{c_lab}}}" if j == 0 else ""
            t = _fm_pool(fm, s_key, ds_keys, [c_key], seeds)
            cells = [_fm_pct_cell(t[f], t["fail"]) for f, _ in FM_BUDGET]
            out.append(f"{first} & {s_lab:8s} & {_fm_fail_cell(t['fail'])} & "
                       + " & ".join(cells) + r" \\")
        if i < len(CLASSIFIERS) - 1:
            out.append(r"\cmidrule(l){1-6}")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


# ---------- RQ4 adversarial training (tab:adv-amr/-main/-clean/-reclass) ----------
#
# Source: results-summaries/adv-training/adv_training_{main,amr,reclass}.csv.
#   main:    clean accuracy (step 3) and re-attack ASR (step 5)
#   amr:     Attack Mitigation Rate, 1 - ASR_adv/ASR_baseline (step 5, normalized)
#   reclass: residual ASR on the frozen RQ1 evader pool (step 4)
# Only Phish-1 and Rug-pull were run through the RQ4 protocol.

ADV_TASKS = [
    ("phish-1",  r"\datasetPhishingOne"),
    ("rug-pull", r"\datasetRugPull"),
]
# paper classifier label -> column prefix used in the RQ4 CSVs
ADV_CLF_KEY = {
    "HSC": "OpcHist", "Forta": "Forta", "CNN": "CNN",
    "ECA": "ECA", "GCN": "GCN", "GAT": "GAT",
}
# CSV `training` value -> paper row label
ADV_TRAINING = {
    "C0 (no adv. training)": "Baseline",
    "Cadv (gen=random)":     r"$+$Random",
    "Cadv (gen=ga)":         r"$+$GA-soft",
}
ADV_HARDENED = [r"$+$Random", r"$+$GA-soft"]
# test-time attacker: (column suffix in the CSV, paper header)
# Must stay in sync with ATK_AGENTS in build_adv_training_table.py. The CSV
# column suffix comes first, the LaTeX header label second.
# All column specs and \cmidrule spans below are derived from this list.
ADV_ATTACKERS = [("random", "Random"), ("mab", "MAB"), ("ga_soft", "GA-soft")]


def _adv_cmidrules(start: int = 3) -> str:
    r"""\cmidrule spans for one group per task, len(ADV_ATTACKERS) wide."""
    n = len(ADV_ATTACKERS)
    return " ".join(fr"\cmidrule(lr){{{start + i * n}-{start + i * n + n - 1}}}"
                    for i in range(len(ADV_TASKS)))
# reclassification source rows: (CSV `source` value, paper row label)
ADV_SOURCES = [
    ("Random",    "Random"),
    ("MAB",       "MAB"),
    ("GA (soft)", "GA-soft"),
    ("GA (hard)", "GA-hard"),
    ("Overall",   "Overall"),
]


def _load_adv(adv_dir: Path) -> tuple[dict, dict, dict]:
    """(main, amr, reclass); main/amr keyed (dataset, training), reclass by
    (classifier, source)."""
    def rows(name):
        return list(csv.DictReader(open(adv_dir / name)))

    main_d = {(r["dataset"], ADV_TRAINING[r["training"]]): r
              for r in rows("adv_training_main.csv")}
    amr_d = {(r["dataset"], ADV_TRAINING[r["training"]]): r
             for r in rows("adv_training_amr.csv")}
    # the reclass CSV interleaves "[ctx] ..." provenance rows among the real
    # source rows; they duplicate main.csv and are not part of the table.
    recl_d = {(r["classifier"], r["source"]): r
              for r in rows("adv_training_reclass.csv")
              if not r["source"].startswith("[ctx]")}
    return main_d, amr_d, recl_d


def _fmt_adv(frac: float) -> str:
    """Percentage at 1 decimal (tab:adv-amr/-clean/-reclass convention).

    A tiny negative AMR (e.g. -9e-6, AMR ~ 0) formats as "-0.0"; normalize that
    signed zero to "0.0". Genuine negatives (<= -0.05) keep their sign.
    """
    s = f"{frac * 100:.1f}"
    return "0.0" if s == "-0.0" else s


def _fmt_adv_bare100(frac: float) -> str:
    """As above, but an exact 1.0 prints as a bare '100' (tab:adv-main
    convention). Guards against a value just under 100 rounding up into a
    false '100'."""
    if frac == 1.0:
        return "100"
    s = f"{frac * 100:.1f}"
    return f"{frac * 100:.2f}" if s == "100.0" else s


def render_adv_amr(adv: tuple) -> str:
    _, amr, _ = adv
    out = [
        r"% tab:adv-amr --- RQ4 Attack Mitigation Rate (body, sec:rq4-adv)",
        r"\begin{table}[!t]",
        r"\caption{Attack Mitigation Rate per classifier, training regime, and "
        r"test-time attacker (\%, higher is better).}",
        r"\label{tab:adv-amr}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        fr"\begin{{tabular}}{{@{{}}ll *{{{len(ADV_TASKS) * len(ADV_ATTACKERS)}}}{{C{{0.92cm}}}}@{{}}}}",
        r"\toprule",
        r"& & " + " & ".join(fr"\multicolumn{{{len(ADV_ATTACKERS)}}}{{c}}{{\textbf{{{lab}}}}}"
                             for _, lab in ADV_TASKS) + r" \\",
        _adv_cmidrules(3),
        r"\textbf{Classifier} & \textbf{Training} & "
        + " & ".join(fr"\textbf{{{h}}}" for _ in ADV_TASKS
                     for _, h in ADV_ATTACKERS) + r" \\",
        r"\midrule",
    ]
    for i, (c_lab, _) in enumerate(CLASSIFIERS):
        key = ADV_CLF_KEY[c_lab]
        for j, tr in enumerate(ADV_HARDENED):
            first = fr"\multirow{{2}}{{*}}{{{c_lab}}}" if j == 0 else ""
            cells = [_fmt_adv(float(amr[(ds, tr)][f"{key}_amr_{atk}"]))
                     for ds, _ in ADV_TASKS for atk, _ in ADV_ATTACKERS]
            out.append(f"{first} & {tr:11s} & "
                       + " & ".join(f"{c:>5s}" for c in cells) + r" \\")
        if i < len(CLASSIFIERS) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def render_adv_main(adv: tuple) -> str:
    main_d, _, _ = adv
    rows = ["Baseline"] + ADV_HARDENED
    out = [
        r"% tab:adv-main --- RQ4 re-attack ASR (App H)",
        r"\begin{table}[!htbp]",
        r"\caption{Re-attack ASR per classifier (\%). \emph{Baseline}: no "
        r"adversarial training; \emph{$+x$}: training augmented with samples "
        r"from attacker $x$. \emph{Rand.}/\emph{GA-soft} columns: ASR under "
        r"each test-time attacker.}",
        r"\label{tab:adv-main}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        fr"\begin{{tabular}}{{ll {' '.join('r' * len(ADV_ATTACKERS) for _ in ADV_TASKS)}}}",
        r"\toprule",
        r" & & " + " & ".join(fr"\multicolumn{{{len(ADV_ATTACKERS)}}}{{c}}{{\textbf{{{lab}}}}}"
                              for _, lab in ADV_TASKS) + r" \\",
        _adv_cmidrules(3),
        r"\textbf{Clf.} & \textbf{Training} & "
        + " & ".join(lab for _ in ADV_TASKS for _, lab in ADV_ATTACKERS) + r" \\",
        r"\midrule",
    ]
    for i, (c_lab, _) in enumerate(CLASSIFIERS):
        key = ADV_CLF_KEY[c_lab]
        for j, tr in enumerate(rows):
            first = fr"\multirow{{3}}{{*}}{{{c_lab}}}" if j == 0 else ""
            cells = [_fmt_adv_bare100(float(main_d[(ds, tr)][f"{key}_asr_{atk}"]))
                     for ds, _ in ADV_TASKS for atk, _ in ADV_ATTACKERS]
            out.append(f"{first} & {tr:11s} & "
                       + " & ".join(f"{c:>5s}" for c in cells) + r" \\")
        if i < len(CLASSIFIERS) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def render_adv_clean(adv: tuple) -> str:
    main_d, _, _ = adv
    cols = ["Baseline"] + ADV_HARDENED
    out = [
        r"% tab:adv-clean --- RQ4 clean accuracy (App H)",
        r"\begin{table*}[!htbp]",
        r"\caption{Clean accuracy per classifier and training regime (\%). "
        r"\emph{Baseline}: no adversarial training; $+$Random, $+$GA-soft: "
        r"training augmented with Random or GA-soft samples.}",
        r"\label{tab:adv-clean}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l rrr rrr}",
        r"\toprule",
        r" & " + " & ".join(fr"\multicolumn{{3}}{{c}}{{\textbf{{{lab}}}}}"
                            for _, lab in ADV_TASKS) + r" \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"\textbf{Clf.} & " + " & ".join(c for _ in ADV_TASKS for c in cols)
        + r" \\",
        r"\midrule",
    ]
    for c_lab, _ in CLASSIFIERS:
        key = ADV_CLF_KEY[c_lab]
        cells = [_fmt_adv(float(main_d[(ds, tr)][f"{key}_clean_acc"]))
                 for ds, _ in ADV_TASKS for tr in cols]
        out.append(f"{c_lab:5s} & " + " & ".join(f"{c:>5s}" for c in cells)
                   + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(out)


def render_adv_reclass(adv: tuple) -> str:
    _, _, recl = adv
    # CSV column suffix per training regime (the reclass columns are indexed by
    # the *training* generator, not by the test-time attacker).
    col = {r"$+$Random": "random", r"$+$GA-soft": "ga"}
    out = [
        r"% tab:adv-reclass --- RQ4 residual ASR on the frozen RQ1 pool (App H)",
        r"\begin{table}[!htbp]",
        r"\caption{Residual ASR (\%) on the RQ1 evasive pool after "
        r"reclassification. Lower is better.}",
        r"\label{tab:adv-reclass}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{ll rr rr}",
        r"\toprule",
        r" & & " + " & ".join(fr"\multicolumn{{2}}{{c}}{{\textbf{{{lab}}}}}"
                              for _, lab in ADV_TASKS) + r" \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"\textbf{Clf.} & \textbf{Source} & "
        + " & ".join(tr for _ in ADV_TASKS for tr in ADV_HARDENED) + r" \\",
        r"\midrule",
    ]
    for i, (c_lab, _) in enumerate(CLASSIFIERS):
        key = ADV_CLF_KEY[c_lab]
        for j, (src_csv, src_lab) in enumerate(ADV_SOURCES):
            first = fr"\multirow{{5}}{{*}}{{{c_lab}}}" if j == 0 else ""
            r = recl[(key, src_csv)]
            cells = [_fmt_adv(float(r[f"{ds}_{col[tr]}"]))
                     for ds, _ in ADV_TASKS for tr in ADV_HARDENED]
            out.append(f"{first} & {src_lab:8s} & "
                       + " & ".join(f"{c:>5s}" for c in cells) + r" \\")
        if i < len(CLASSIFIERS) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parent.parent
    ap.add_argument(
        "--csv",
        type=Path,
        default=repo_root / "results-summaries" / "asr_agg.csv",
    )
    ap.add_argument(
        "--only",
        choices=[
            "evasion", "cost", "bloat",
            "cost-per-task", "bloat-per-task",
            "classifier-perf", "failure-modes",
            "adv-amr", "adv-main", "adv-clean", "adv-reclass",
        ],
        default=None,
        help="Render only one table (default: all five RQ1/RQ2 tables).",
    )
    ap.add_argument(
        "--models-root",
        type=Path,
        default=repo_root / "models",
        help="Root of per-dataset model dirs (for classifier-perf).",
    )
    ap.add_argument(
        "--failure-csv",
        type=Path,
        default=repo_root / "results-summaries" / "failure_modes_per_seed.csv",
        help="Failure-mode aggregate (for failure-modes).",
    )
    ap.add_argument(
        "--adv-dir",
        type=Path,
        default=repo_root / "results-summaries" / "adv-training",
        help="Directory holding adv_training_{main,amr,reclass}.csv "
             "(for the adv-* tables).",
    )
    args = ap.parse_args()

    # classifier-perf reads models/*/metrics.json, failure-modes reads
    # failure_modes_per_seed.csv and the adv-* tables read the three RQ4 CSVs,
    # none of them asr_agg.csv; route them separately so we don't force-load
    # the CSV when rendering them.
    if args.only == "classifier-perf":
        print(render_classifier_perf(args.models_root))
        return
    if args.only == "failure-modes":
        print(render_failure_modes(args.failure_csv))
        return
    adv_renderers = {
        "adv-amr":     render_adv_amr,
        "adv-main":    render_adv_main,
        "adv-clean":   render_adv_clean,
        "adv-reclass": render_adv_reclass,
    }
    if args.only in adv_renderers:
        print(adv_renderers[args.only](_load_adv(args.adv_dir)))
        return

    data = load(args.csv)

    renderers = {
        "evasion":        render_evasion,
        "cost":           render_cost,
        "bloat":          render_bloat,
        "cost-per-task":  render_cost_per_task,
        "bloat-per-task": render_bloat_per_task,
    }
    names = [args.only] if args.only else list(renderers)
    for i, name in enumerate(names):
        if i > 0:
            print()
        print(renderers[name](data))


if __name__ == "__main__":
    main()
