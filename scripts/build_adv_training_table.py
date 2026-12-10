#!/usr/bin/env python3
"""Build the adversarial-training tables.

TABLE 1 — Clean accuracy + ASR (under Random / GA-soft) per (dataset, training).
  Rows: C0 baseline + Cadv per gen_agent. Columns: per classifier.

TABLE 3 — Attack Mitigation Rate per Cadv variant.
  AMR = (ASR_C0 − ASR_Cadv) / ASR_C0 (only defined for Cadv rows).

TABLE 2 — Residual ASR on main-grid evasive pool.
  Rows: generator that produced the original main-grid pool
        (random_soft, mab_soft, ga_soft, ga_hard, Overall).
  Cols: 4 hardened models = (dataset, gen_agent).
  Cells = % of pool that remains evasive on Cadv (lower = better).

Outputs (CSV + pretty text):
  results-summaries/adv-training/adv_training_main.csv
  results-summaries/adv-training/adv_training_amr.csv
  results-summaries/adv-training/adv_training_reclass.csv

Needs: the per-cell files under results-adv-training/adv-training/ written by
scripts/adv_training/run_cell.sh, merged and completed as in Docs/adversarial_training.md.

Pass --markdown to also dump Markdown versions to stdout.
Classifiers with no results are skipped cleanly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ADV_DIR = ROOT / "results-adv-training" / "adv-training"
OUT_DIR = ROOT / "results-summaries" / "adv-training"
OUT_MAIN = OUT_DIR / "adv_training_main.csv"
OUT_AMR = OUT_DIR / "adv_training_amr.csv"
OUT_RECLASS = OUT_DIR / "adv_training_reclass.csv"

DATASETS = ["phishing1", "rug_pull"]
DATASET_SHORT = {
    "phishing1": "phish-1",
    "rug_pull": "rug-pull",
}
CLASSIFIERS = [
    "opcode_histogram",
    "forta_ngram",
    "cnn_bytecode",
    "gat_cfg",
    "gcn_cfg",
    "eca_efficientnet",
]
CLASSIFIER_SHORT = {
    "opcode_histogram": "OpcHist",
    "forta_ngram": "Forta",
    "cnn_bytecode": "CNN",
    "gat_cfg": "GAT",
    "gcn_cfg": "GCN",
    "eca_efficientnet": "ECA",
}
GEN_AGENTS = ["random", "ga"]
# Must stay in sync with EVALUATED_AGENTS in adv_evaluate_parallel.py. An agent
# present in the re-attack but missing here is silently dropped from every table:
# columns are generated from this list, so the results exist on disk and simply
# never appear.
ATK_AGENTS = ["random", "mab", "ga"]
# CSV/column suffix per agent. "ga" is written as "ga_soft", the name of the
# soft-label setting elsewhere; everything else uses
# its own name. Column construction reads this rather than hardcoding agents,
# so adding an agent to ATK_AGENTS is enough to make it appear in every table.
AGENT_COL = {"ga": "ga_soft"}
RECLASS_VARIANTS = ["random_soft", "mab_soft", "ga_soft", "ga_hard"]
RECLASS_VARIANT_SHORT = {
    "random_soft": "Random",
    "mab_soft": "MAB",
    "ga_soft": "GA (soft)",
    "ga_hard": "GA (hard)",
}


def reclass_variant(run_dir: str):
    name = run_dir.rstrip("/").split("/")[-1]
    parts = name.split("_")
    if len(parts) < 4:
        return None
    return "_".join(parts[2:])


def load_json(p: Path):
    with p.open() as f:
        return json.load(f)


def entry_for(entries, agent):
    for e in entries or []:
        if e.get("agent") == agent:
            return e
    return None


def build_row(dataset: str, classifier: str, gen_agent: str):
    d = ADV_DIR / dataset / classifier / f"cadv_{gen_agent}"
    if not all((d / f).exists() for f in ("clean_accuracy.json", "reattack.json", "reclassify.json")):
        return None

    clean = load_json(d / "clean_accuracy.json")
    reatk = load_json(d / "reattack.json")
    reclass = load_json(d / "reclassify.json")

    row: dict = {"dataset": dataset, "classifier": classifier, "gen_agent": gen_agent}
    c0 = clean["clean_accuracy"]["c0"]
    cadv = clean["clean_accuracy"]["cadv"]
    row["clean_acc_c0"] = c0["accuracy"]
    row["clean_acc_cadv"] = cadv["accuracy"]

    atk = reatk.get("attack", {})
    c0_entries = atk.get("c0", [])
    cadv_entries = atk.get("cadv", [])
    n_vals = []
    for a in ATK_AGENTS:
        c0e = entry_for(c0_entries, a)
        cae = entry_for(cadv_entries, a)
        row[f"asr_{a}_c0"] = c0e["evasion_rate"] if c0e else None
        row[f"asr_{a}_cadv"] = cae["evasion_rate"] if cae else None
        if cae and "n_samples" in cae:
            n_vals.append(cae["n_samples"])
        if c0e and "n_samples" in c0e:
            n_vals.append(c0e["n_samples"])
    row["n_attack"] = max(n_vals) if n_vals else None

    if isinstance(reclass, list) and reclass:
        tot = sum(int(r.get("original_n_evasive", 0)) for r in reclass)
        still = sum(int(r.get("still_evasive", 0)) for r in reclass)
        row["reclassify_rate"] = (1 - still / tot) if tot else None
        row["reclassify_n_evasive"] = tot
        row["reclassify_still"] = still
        for v in RECLASS_VARIANTS:
            sub = [r for r in reclass if reclass_variant(r.get("run_dir", "")) == v]
            t = sum(int(r.get("original_n_evasive", 0)) for r in sub)
            s = sum(int(r.get("still_evasive", 0)) for r in sub)
            row[f"reclassify_rate_{v}"] = (1 - s / t) if t else None
            row[f"reclassify_n_{v}"] = t
            row[f"reclassify_still_{v}"] = s
    else:
        for k in ("reclassify_rate", "reclassify_n_evasive", "reclassify_still"):
            row[k] = None
        for v in RECLASS_VARIANTS:
            row[f"reclassify_rate_{v}"] = None
            row[f"reclassify_n_{v}"] = None
            row[f"reclassify_still_{v}"] = None

    row["_c0_from_rq1"] = reatk.get("c0_extracted_from_rq1")
    row["_atk_c0"] = c0_entries
    row["_atk_cadv"] = cadv_entries
    return row


def pct(x):
    return "—" if x is None or pd.isna(x) else f"{100 * x:.1f}"


def _amr(asr_c0, asr_cadv):
    if asr_c0 is None or asr_cadv is None or asr_c0 == 0:
        return None
    return (asr_c0 - asr_cadv) / asr_c0


def fmt_cell(text, w, a):
    if a == "r":
        return text.rjust(w)
    if a == "c":
        return text.center(w)
    return text.ljust(w)


# ---------- TABLE 1 ----------

def build_main_rows(by_key):
    present_clfs = []
    for clf in CLASSIFIERS:
        if any((ds, clf, ga) in by_key for ds in DATASETS for ga in GEN_AGENTS):
            present_clfs.append(clf)

    rows = []
    for ds in DATASETS:
        c0_per_clf = {}
        for clf in present_clfs:
            ref = by_key.get((ds, clf, "random")) or by_key.get((ds, clf, "ga"))
            if ref is not None:
                # One asr_<agent> key per ATK_AGENTS entry. Hardcoding random/ga
                # here would leave asr_mab absent from the cell, so the CSV writer
                # would emit an empty MAB column even though the data was loaded.
                c0_per_clf[clf] = {"clean": ref["clean_acc_c0"]}
                for a in ATK_AGENTS:
                    c0_per_clf[clf][f"asr_{a}"] = ref.get(f"asr_{a}_c0")
        rows.append({
            "dataset": ds, "training": "C0 (no adv. training)",
            "per_clf": {clf: c0_per_clf.get(clf, {}) for clf in present_clfs},
        })
        for ga in GEN_AGENTS:
            per = {}
            for clf in present_clfs:
                r = by_key.get((ds, clf, ga))
                if r is None:
                    per[clf] = {}
                else:
                    per[clf] = {"clean": r["clean_acc_cadv"]}
                    for a in ATK_AGENTS:
                        per[clf][f"asr_{a}"] = r.get(f"asr_{a}_cadv")
            rows.append({
                "dataset": ds, "training": f"Cadv (gen={ga})",
                "per_clf": per,
            })
    return rows, present_clfs


def print_main_text(main_rows, clfs):
    header_top = ["", ""]
    header_bot = ["Dataset", "Training"]
    col_widths = [10, 22]
    align = ["l", "l"]
    for clf in clfs:
        # Every one of these four lists must stay the same length as header_bot:
        # 1 "clean" column + one per ATK_AGENTS. Hardcoding three entries here is
        # what broke when MAB was added.
        ncol = 1 + len(ATK_AGENTS)
        header_top += [CLASSIFIER_SHORT.get(clf, clf)] + [""] * (ncol - 1)
        header_bot += ["clean"] + [f"ASR_{AGENT_COL.get(a, a)}" for a in ATK_AGENTS]
        col_widths += [6] + [11] * len(ATK_AGENTS)
        align += ["r"] * ncol

    data_rows = []
    current_ds = None
    for row in main_rows:
        ds = DATASET_SHORT.get(row["dataset"], row["dataset"])
        cells = [ds if ds != current_ds else "", row["training"]]
        current_ds = ds
        for clf in clfs:
            cell = row["per_clf"].get(clf, {})
            cells += [pct(cell.get("clean"))] + [pct(cell.get(f"asr_{a}")) for a in ATK_AGENTS]
        data_rows.append(cells)
        if row["training"].startswith("Cadv (gen=ga)"):
            data_rows.append(None)
    if data_rows and data_rows[-1] is None:
        data_rows.pop()

    total = sum(col_widths) + 3 * (len(col_widths) - 1)
    print("=" * total)
    print("TABLE 1 — Adversarial training (all values are percentages)")
    print("   clean = accuracy on clean test set.")
    print("   ASR_random  = attack success rate under the Random attacker (matched test subset).")
    print("   ASR_<agent> = attack success rate per re-attack agent (matched subset): " + ", ".join(ATK_AGENTS) + ".")
    print("   C0 = baseline model. Cadv (gen=X) = retrained on C0 + adv examples from gen X.")
    print("=" * total)

    print("   ".join(fmt_cell(h, col_widths[i], align[i]) for i, h in enumerate(header_top)))
    print("   ".join(fmt_cell(h, col_widths[i], align[i]) for i, h in enumerate(header_bot)))
    print("-" * total)
    for row in data_rows:
        if row is None:
            print("-" * total)
        else:
            print("   ".join(fmt_cell(str(c), col_widths[i], align[i]) for i, c in enumerate(row)))
    print()


def write_main_csv(main_rows, clfs):
    records = []
    for row in main_rows:
        rec = {
            "dataset": DATASET_SHORT.get(row["dataset"], row["dataset"]),
            "training": row["training"],
        }
        for clf in clfs:
            cell = row["per_clf"].get(clf, {})
            short = CLASSIFIER_SHORT.get(clf, clf)
            rec[f"{short}_clean_acc"] = cell.get("clean")
            # Derived from ATK_AGENTS, not hardcoded: an agent added to the
            # re-attack but not emitted here is read from disk and then silently
            # dropped from the CSV. "ga" keeps its historical "ga_soft" column
            # name so existing table code still resolves.
            for a in ATK_AGENTS:
                rec[f"{short}_asr_{AGENT_COL.get(a, a)}"] = cell.get(f"asr_{a}")
        records.append(rec)
    OUT_MAIN.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUT_MAIN, index=False)


def print_main_markdown(main_rows, clfs):
    header_top = ["Dataset", "Training"]
    header_bot = [":---", ":---"]
    for clf in clfs:
        short = CLASSIFIER_SHORT.get(clf, clf)
        header_top += [f"{short} clean"] + [f"{short} ASR_{AGENT_COL.get(a, a)}" for a in ATK_AGENTS]
        header_bot += ["---:"] * (1 + len(ATK_AGENTS))
    print("| " + " | ".join(header_top) + " |")
    print("| " + " | ".join(header_bot) + " |")
    for row in main_rows:
        ds = DATASET_SHORT.get(row["dataset"], row["dataset"])
        cells = [ds, row["training"]]
        for clf in clfs:
            cell = row["per_clf"].get(clf, {})
            cells += [pct(cell.get("clean"))] + [pct(cell.get(f"asr_{a}")) for a in ATK_AGENTS]
        print("| " + " | ".join(cells) + " |")
    print()


# ---------- TABLE 3 (AMR) ----------

def print_amr_text(by_key, clfs):
    print("=" * 78)
    print("TABLE 3 — Attack Mitigation Rate (AMR) per classifier / gen_agent / attacker")
    print("   AMR = (ASR_C0 − ASR_Cadv) / ASR_C0  (higher = better; 100 = full mitigation)")
    print("   One AMR column per re-attack agent: " + ", ".join(ATK_AGENTS) + ".")
    print("=" * 78)

    header_top = ["", ""]
    header_bot = ["Dataset", "Training"]
    widths = [10, 18]
    align = ["l", "l"]
    for clf in clfs:
        header_top += [CLASSIFIER_SHORT.get(clf, clf)] + [""] * (len(ATK_AGENTS) - 1)
        header_bot += [f"AMR_{AGENT_COL.get(a, a)}" for a in ATK_AGENTS]
        widths += [11] * len(ATK_AGENTS)
        align += ["r"] * len(ATK_AGENTS)

    total = sum(widths) + 3 * (len(widths) - 1)
    print("   ".join(fmt_cell(h, widths[i], align[i]) for i, h in enumerate(header_top)))
    print("   ".join(fmt_cell(h, widths[i], align[i]) for i, h in enumerate(header_bot)))
    print("-" * total)

    current_ds = None
    for ds_idx, ds in enumerate(DATASETS):
        for ga in GEN_AGENTS:
            ds_lbl = DATASET_SHORT.get(ds, ds)
            cells = [ds_lbl if ds_lbl != current_ds else "", f"Cadv (gen={ga})"]
            current_ds = ds_lbl
            for clf in clfs:
                r = by_key.get((ds, clf, ga))
                if r is None:
                    cells += ["—"] * len(ATK_AGENTS)
                else:
                    cells += [pct(_amr(r.get(f"asr_{a}_c0"), r.get(f"asr_{a}_cadv")))
                              for a in ATK_AGENTS]
            print("   ".join(fmt_cell(str(c), widths[i], align[i]) for i, c in enumerate(cells)))
        if ds_idx != len(DATASETS) - 1:
            print("-" * total)
    print()


def write_amr_csv(by_key, clfs):
    records = []
    for ds in DATASETS:
        for ga in GEN_AGENTS:
            rec = {"dataset": DATASET_SHORT.get(ds, ds), "training": f"Cadv (gen={ga})"}
            has_any = False
            for clf in clfs:
                r = by_key.get((ds, clf, ga))
                short = CLASSIFIER_SHORT.get(clf, clf)
                # One AMR column per re-attack agent, derived from ATK_AGENTS.
                if r is None:
                    for a in ATK_AGENTS:
                        rec[f"{short}_amr_{AGENT_COL.get(a, a)}"] = None
                else:
                    for a in ATK_AGENTS:
                        rec[f"{short}_amr_{AGENT_COL.get(a, a)}"] = _amr(
                            r.get(f"asr_{a}_c0"), r.get(f"asr_{a}_cadv"))
                    has_any = True
            if has_any:
                records.append(rec)
    OUT_AMR.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUT_AMR, index=False)


def print_amr_markdown(by_key, clfs):
    header_top = ["Dataset", "Training"]
    header_bot = [":---", ":---"]
    for clf in clfs:
        short = CLASSIFIER_SHORT.get(clf, clf)
        header_top += [f"{short} AMR_{AGENT_COL.get(a, a)}" for a in ATK_AGENTS]
        header_bot += ["---:"] * len(ATK_AGENTS)
    print("| " + " | ".join(header_top) + " |")
    print("| " + " | ".join(header_bot) + " |")
    for ds in DATASETS:
        for ga in GEN_AGENTS:
            cells = [DATASET_SHORT.get(ds, ds), f"Cadv (gen={ga})"]
            for clf in clfs:
                r = by_key.get((ds, clf, ga))
                if r is None:
                    cells += ["—"] * len(ATK_AGENTS)
                else:
                    cells += [pct(_amr(r.get(f"asr_{a}_c0"), r.get(f"asr_{a}_cadv")))
                              for a in ATK_AGENTS]
            print("| " + " | ".join(cells) + " |")
    print()


# ---------- TABLE 2 (residual ASR on the main-grid pool) ----------

def print_reclass_text(by_key, clfs):
    print("=" * 78)
    print("TABLE 2 — Residual ASR on main-grid evasive pool per hardened model (lower=better)")
    print("   rows  : generator that produced the original main-grid evasive samples")
    print("   cols  : hardened model = classifier retrained on (dataset, gen_agent)")
    print("   value : % of that main-grid pool that remains evasive on Cadv")
    print("           (= still_evasive / original_n_evasive; 0 = fully reclassified)")
    print("=" * 78)
    print()

    hardened = [(ds, ga) for ds in DATASETS for ga in GEN_AGENTS]
    ds_labels = [DATASET_SHORT[ds] for ds, _ in hardened]
    trained_labels = [f"trained on: {ga}" for _, ga in hardened]

    for clf in clfs:
        if not any((ds, clf, ga) in by_key for ds, ga in hardened):
            continue
        short = CLASSIFIER_SHORT.get(clf, clf)
        title = f"  {short} ({clf})"
        print(title)
        print("  " + "-" * (len(title) - 2))

        widths = [max(len("source"), 11)] + [
            max(len(ds_labels[i]), len(trained_labels[i]), 11)
            for i in range(len(hardened))
        ]
        align = ["l"] + ["r"] * len(hardened)
        sep_total = sum(widths) + 3 * (len(widths) - 1)

        top = [""] + ds_labels
        bot = ["source"] + trained_labels
        print("  " + "   ".join(fmt_cell(h, widths[i], align[i]) for i, h in enumerate(top)))
        print("  " + "   ".join(fmt_cell(h, widths[i], align[i]) for i, h in enumerate(bot)))
        print("  " + "-" * sep_total)

        for v in RECLASS_VARIANTS:
            cells = [RECLASS_VARIANT_SHORT.get(v, v)]
            for ds, ga in hardened:
                r = by_key.get((ds, clf, ga))
                val = (1 - r[f"reclassify_rate_{v}"]) if r and r[f"reclassify_rate_{v}"] is not None else None
                cells.append(pct(val) if val is not None else "—")
            print("  " + "   ".join(fmt_cell(str(c), widths[i], align[i]) for i, c in enumerate(cells)))

        print("  " + "-" * sep_total)
        cells = ["Overall"]
        for ds, ga in hardened:
            r = by_key.get((ds, clf, ga))
            val = (1 - r["reclassify_rate"]) if r and r["reclassify_rate"] is not None else None
            cells.append(pct(val) if val is not None else "—")
        print("  " + "   ".join(fmt_cell(str(c), widths[i], align[i]) for i, c in enumerate(cells)))
        print()


def write_reclass_csv(by_key, clfs):
    """Cells = residual-ASR (still_evasive / original_n_evasive). Plus three
    `[ctx]` rows per classifier restating Cadv's clean acc + test-time ASR for
    cross-reference, so the file is self-contained."""
    hardened = [(ds, ga) for ds in DATASETS for ga in GEN_AGENTS]
    records = []
    for clf in clfs:
        if not any((ds, clf, ga) in by_key for ds, ga in hardened):
            continue
        short = CLASSIFIER_SHORT.get(clf, clf)
        for v in RECLASS_VARIANTS + ["overall"]:
            label = RECLASS_VARIANT_SHORT.get(v, v) if v != "overall" else "Overall"
            rec = {"classifier": short, "source": label}
            for ds, ga in hardened:
                col = f"{DATASET_SHORT[ds]}_{ga}"
                r = by_key.get((ds, clf, ga))
                if r is None:
                    rec[col] = None
                elif v == "overall":
                    rate = r["reclassify_rate"]
                    rec[col] = (1 - rate) if rate is not None else None
                else:
                    rate = r[f"reclassify_rate_{v}"]
                    rec[col] = (1 - rate) if rate is not None else None
            records.append(rec)
        for label, key in (
            ("[ctx] clean_acc_cadv", "clean_acc_cadv"),
            *[(f"[ctx] asr_{a}_cadv", f"asr_{a}_cadv") for a in ATK_AGENTS],
        ):
            rec = {"classifier": short, "source": label}
            for ds, ga in hardened:
                col = f"{DATASET_SHORT[ds]}_{ga}"
                r = by_key.get((ds, clf, ga))
                rec[col] = r[key] if r else None
            records.append(rec)
    OUT_RECLASS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUT_RECLASS, index=False)


def print_reclass_markdown(by_key, clfs):
    hardened = [(ds, ga) for ds in DATASETS for ga in GEN_AGENTS]
    col_labels = [f"{DATASET_SHORT[ds]}<br>trained on: {ga}" for ds, ga in hardened]
    for clf in clfs:
        if not any((ds, clf, ga) in by_key for ds, ga in hardened):
            continue
        short = CLASSIFIER_SHORT.get(clf, clf)
        print(f"**{short}** ({clf})  — cells = residual ASR on the main-grid pool (lower=better)")
        print()
        print("| source | " + " | ".join(col_labels) + " |")
        print("| :--- | " + " | ".join(["---:"] * len(col_labels)) + " |")
        for v in RECLASS_VARIANTS:
            cells = [RECLASS_VARIANT_SHORT.get(v, v)]
            for ds, ga in hardened:
                r = by_key.get((ds, clf, ga))
                val = (1 - r[f"reclassify_rate_{v}"]) if r and r[f"reclassify_rate_{v}"] is not None else None
                cells.append(pct(val) if val is not None else "—")
            print("| " + " | ".join(cells) + " |")
        cells = ["**Overall**"]
        for ds, ga in hardened:
            r = by_key.get((ds, clf, ga))
            val = (1 - r["reclassify_rate"]) if r and r["reclassify_rate"] is not None else None
            cells.append(pct(val) if val is not None else "—")
        print("| " + " | ".join(cells) + " |")
        print()


# ---------- MAIN ----------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", action="store_true",
                        help="also dump Markdown versions of all tables")
    args = parser.parse_args()

    by_key: dict = {}
    rows = []
    skipped = []
    for ds in DATASETS:
        for clf in CLASSIFIERS:
            for ga in GEN_AGENTS:
                r = build_row(ds, clf, ga)
                if r is None:
                    skipped.append(f"{DATASET_SHORT.get(ds, ds)}/{clf}/cadv_{ga}")
                else:
                    rows.append(r)
                    by_key[(ds, clf, ga)] = r

    main_rows, present_clfs = build_main_rows(by_key)

    write_main_csv(main_rows, present_clfs)
    write_amr_csv(by_key, present_clfs)
    write_reclass_csv(by_key, present_clfs)
    print(f"Wrote {OUT_MAIN}")
    print(f"Wrote {OUT_AMR}")
    print(f"Wrote {OUT_RECLASS}")
    print()

    print_main_text(main_rows, present_clfs)
    print_amr_text(by_key, present_clfs)
    print_reclass_text(by_key, present_clfs)

    if args.markdown:
        print("=" * 78)
        print("MARKDOWN — Table 1")
        print("=" * 78)
        print_main_markdown(main_rows, present_clfs)
        print("=" * 78)
        print("MARKDOWN — Table 3 (AMR)")
        print("=" * 78)
        print_amr_markdown(by_key, present_clfs)
        print("=" * 78)
        print("MARKDOWN — Table 2")
        print("=" * 78)
        print_reclass_markdown(by_key, present_clfs)

    warnings = []
    for r in rows:
        key = f"{DATASET_SHORT.get(r['dataset'], r['dataset'])}/{r['classifier']}/cadv_{r['gen_agent']}"
        c0_map = {e.get("agent"): e for e in r["_atk_c0"]}
        cadv_map = {e.get("agent"): e for e in r["_atk_cadv"]}
        for a in ATK_AGENTS:
            c0e, cae = c0_map.get(a), cadv_map.get(a)
            if c0e and cae and c0e.get("n_samples") != cae.get("n_samples"):
                warnings.append(
                    f"[n_samples mismatch] {key} agent={a}: "
                    f"c0={c0e.get('n_samples')} vs cadv={cae.get('n_samples')}"
                )
        if r["_c0_from_rq1"] is not True:
            warnings.append(f"[c0_extracted_from_rq1 != True] {key}: {r['_c0_from_rq1']!r}")
        da = r["clean_acc_cadv"] - r["clean_acc_c0"]
        if abs(da) > 0.05:
            warnings.append(f"[|Δ clean acc| > 5pp] {key}: {100*da:+.1f}pp")
        for a in ATK_AGENTS:
            c0v = r.get(f"asr_{a}_c0")
            cav = r.get(f"asr_{a}_cadv")
            if c0v is not None and cav is not None and (cav - c0v) > 0.05:
                warnings.append(
                    f"[Δ ASR_{a} > +5pp — adv training regressed] {key}: "
                    f"{100*(cav - c0v):+.1f}pp"
                )

    print("--- sanity warnings ---")
    if warnings:
        for w in warnings:
            print(w)
    else:
        print("(none)")

    if skipped:
        print("\n--- skipped (no results yet) ---")
        for s in skipped:
            print(s)


if __name__ == "__main__":
    main()
