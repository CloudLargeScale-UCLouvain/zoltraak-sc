#!/usr/bin/env python3
"""
Evaluate the EVeilM obfuscation baseline (De Rosa et al., "Seeing Through EVM
Bytecode Obfuscation") against our classifiers.

EVeilM is a one-shot obfuscator, not a search: it applies a fixed technique set
once, with no classifier feedback. Each of its 15 configurations therefore
costs exactly one query per contract. That is the point of the comparison —
it isolates what our optimizer loop and our extra transforms buy over a
published obfuscator run end-to-end.

Requires scripts/extract_eveilm_baseline.py to have been run first.

Reported per configuration:
    asr_raw          fraction of attack samples the classifier calls benign,
                     counting configurations that failed to emit bytecode as
                     failures. This is the number prior work would report.
    asr_constrained  as above, but the variant must also survive our
                     problem-space filter: valid hex, within EIP-170, and every
                     statically-resolvable PUSH+JUMP/JUMPI target landing on a
                     JUMPDEST. Non-deployable evasions do not count.

Not every configuration emits bytecode for every contract: the De Rosa artifact
carries a `<<PLACEHOLDER>>` marker where one failed (71/552 Phis1 samples, on
every FuncSigTransform configuration). Those count as attack failures under
asr_*, since a tool that emits nothing has evaded nothing; asr_*_of_produced
re-reports over only the emitted samples so the choice of denominator is visible
rather than baked in.

Three aggregate rows are also emitted, all *more generous* to the baseline than
any single configuration:

    best_raw          the configuration maximising raw ASR for this classifier
    best_constrained  the configuration maximising constrained ASR
                      Both are oracle choices: a real attacker cannot know in
                      advance which of the 15 beats a given detector. Each row
                      carries its own configuration's numbers — a single "best"
                      row would attribute one configuration's raw score to
                      another's label whenever the two winners differ.
    union             a sample counts as evaded if any configuration evades it,
                      with queries counted as the number tried until the first
                      success (<=15). This is the honest query-matched analogue
                      of our sequential T=30 budget.

Note we do NOT penalise the baseline for semantic equivalence. De Rosa et al.
report hevm equivalence of only 15-28% for EVeilM, so the true problem-space
success rate is bounded well below asr_constrained; ignoring that keeps the
comparison conservative in the baseline's favour.

Usage:
    python scripts/run_baseline_eveilm.py \\
        --dataset phishing1_PhishingHook --classifier opcode_histogram

    python scripts/run_baseline_eveilm.py --all          # every dataset x classifier
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from classifiers.factory import Classifier
from core.dataset_registry import ALL_CLASSIFIERS, PROJECT_ROOT, model_kwargs_for
from core.eveilm_combos import ALL_COMBOS, label, parse_combo_arg, techniques
from evm.disassembler import disassemble, normalize_hex
from evm.opcodes import get_push_size
from evm.validator import EVM_MAX_SIZE, is_deployable

BASELINE_ROOT = PROJECT_ROOT / "data" / "baselines" / "eveilm"
DATASETS_WITH_BASELINE = ["phishing1_PhishingHook", "honeypots_matched"]

# Rows that carry no bytecode. <<PLACEHOLDER>> is De Rosa's marker, written by
# their pipeline when a configuration produced no output (every
# FuncSigTransform configuration, 71/552 phishing samples). <<FAILED>> is ours,
# written by scripts/generate_eveilm_corrected.py when the obfuscator raises
# (2/552). Both mean the same thing here: nothing was produced, so nothing was
# evaded.
PLACEHOLDER = "<<PLACEHOLDER>>"
NO_OUTPUT = {PLACEHOLDER, "<<FAILED>>"}


# ---------------------------------------------------------------------------
# Problem-space filter
# ---------------------------------------------------------------------------

def broken_jump_targets(bytecode_hex: str) -> int:
    """Count PUSH+JUMP/JUMPI pairs whose static target is not a JUMPDEST."""
    insts = disassemble(normalize_hex(bytecode_hex))
    jumpdests = {i.offset for i in insts if i.opcode == 0x5B}
    broken = 0
    for i, inst in enumerate(insts):
        if inst.opcode in (0x56, 0x57) and i > 0:  # JUMP / JUMPI
            prev = insts[i - 1]
            size = get_push_size(prev.opcode)
            if 0 < size <= 2:
                try:
                    target = int(prev.operand, 16) if prev.operand else 0
                except ValueError:
                    continue
                if target != 0 and target not in jumpdests:
                    broken += 1
    return broken


def evaluate_variant(raw_line: str):
    """Classify one obfuscated line as produced / deployable, and normalise it.

    Returns (bytecode_or_None, produced, deployable, reason).
    """
    text = raw_line.strip()
    if not text or text in NO_OUTPUT:
        return None, False, False, "not_produced"
    try:
        bc = normalize_hex(text)
    except Exception:
        return None, False, False, "unparseable"
    if not bc:
        return None, False, False, "empty"

    ok, reason = is_deployable(bc)
    if not ok:
        return bc, True, False, reason
    try:
        n_broken = broken_jump_targets(bc)
    except Exception as exc:
        return bc, True, False, f"disassembly_failed: {exc}"
    if n_broken:
        return bc, True, False, f"broken_jump_targets: {n_broken}"
    return bc, True, True, ""


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def load_baseline(dataset: str, combos, root=None):
    """Load the attack set and its obfuscated variants."""
    out_dir = (root or BASELINE_ROOT) / dataset
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"No extracted baseline at {out_dir}.\n"
            f"Run: python scripts/extract_eveilm_baseline.py"
        )
    manifest = json.loads(manifest_path.read_text())

    attack_path = Path(manifest["attack_set_file"])
    originals = [normalize_hex(l.strip())
                 for l in attack_path.read_text().splitlines() if l.strip()]
    names = manifest["sample_names"]
    n = len(originals)
    if len(names) != n:
        raise SystemExit(f"manifest has {len(names)} names for {n} samples")

    variants = {}
    for combo in combos:
        path = out_dir / f"combo{combo:02d}.txt"
        if not path.exists():
            raise SystemExit(f"Missing {path}; re-run the extractor.")
        rows = path.read_text().splitlines()
        if len(rows) != n:
            raise SystemExit(
                f"combo{combo:02d} has {len(rows)} rows for {n} attack samples")
        variants[combo] = rows

    return manifest, originals, names, variants


def evaluate_cell(dataset, classifier_name, combos, verbose=True, root=None):
    """Evaluate every configuration of the baseline for one (dataset, classifier)."""
    manifest, originals, names, variants = load_baseline(dataset, combos, root)
    n = len(originals)

    clf = Classifier.create(classifier_name,
                            **model_kwargs_for(classifier_name, dataset))

    if verbose:
        print(f"\n=== {dataset} / {classifier_name} ===")
        print(f"  attack set: {n} samples, {len(combos)} configurations")

    t0 = time.time()

    # Baseline confidence on the untouched contracts. The shared attack set is
    # the intersection of correctly-classified malicious samples, so every one
    # of these should come back malicious; report it if not.
    orig_conf, n_orig_benign = [], 0
    for bc in originals:
        is_mal, conf = clf.predict(bc)
        orig_conf.append(conf)
        if not is_mal:
            n_orig_benign += 1
    if n_orig_benign and verbose:
        print(f"  WARNING: {n_orig_benign}/{n} originals already classified "
              f"benign — attack set and model are out of sync")

    per_combo, per_sample = {}, {name: {} for name in names}

    for combo in combos:
        rows = variants[combo]
        n_produced = n_deployable = 0
        evaded_raw = evaded_con = 0
        bytes_added, conf_drop = [], []

        for i, (name, row) in enumerate(zip(names, rows)):
            bc, produced, deployable, reason = evaluate_variant(row)
            rec = {"produced": produced, "deployable": deployable,
                   "reason": reason, "evasive_raw": False,
                   "evasive_constrained": False}

            if produced:
                n_produced += 1
                is_mal, conf = clf.predict(bc)
                rec["confidence"] = conf
                rec["evasive_raw"] = not is_mal
                bytes_added.append(len(bc) // 2 - len(originals[i]) // 2)
                conf_drop.append(orig_conf[i] - conf)
                if deployable:
                    n_deployable += 1
                    rec["evasive_constrained"] = not is_mal
                if rec["evasive_raw"]:
                    evaded_raw += 1
                if rec["evasive_constrained"]:
                    evaded_con += 1

            per_sample[name][combo] = rec

        per_combo[combo] = {
            "combo": combo,
            "label": label(combo),
            "techniques": techniques(combo),
            "n_samples": n,
            "n_produced": n_produced,
            "n_deployable": n_deployable,
            "produced_rate": n_produced / n,
            "deployable_rate": n_deployable / n,
            "n_evasions_raw": evaded_raw,
            "n_evasions_constrained": evaded_con,
            "asr_raw": evaded_raw / n,
            "asr_constrained": evaded_con / n,
            "queries_per_sample": 1.0,
            "mean_bytes_added": float(np.mean(bytes_added)) if bytes_added else 0.0,
            "median_bytes_added": float(np.median(bytes_added)) if bytes_added else 0.0,
            "mean_confidence_drop": float(np.mean(conf_drop)) if conf_drop else 0.0,
        }
        if verbose:
            c = per_combo[combo]
            print(f"    combo{combo:02d} {c['label']:<8} "
                  f"ASR raw={c['asr_raw']:6.1%}  constrained={c['asr_constrained']:6.1%}  "
                  f"deployable={c['deployable_rate']:6.1%}  "
                  f"Δbytes={c['mean_bytes_added']:+8.0f}")

    aggregates = _aggregate(per_combo, per_sample, names, combos, n)

    if verbose:
        b, u = aggregates["best"], aggregates["union"]
        # Two separate winners: the configuration maximising raw ASR is usually
        # not the one maximising constrained ASR. Reporting one label against
        # both numbers would attribute another configuration's score to it.
        braw, bcon = b["best_combo_by_raw"], b["best_combo"]
        craw, ccon = per_combo[braw], per_combo[bcon]
        print(f"    {'BEST(raw)':<16} ASR raw={craw['asr_raw']:6.1%}  "
              f"constrained={craw['asr_constrained']:6.1%}  "
              f"(combo{braw:02d} {craw['label']}, 1 query, oracle)")
        print(f"    {'BEST(constr.)':<16} ASR raw={ccon['asr_raw']:6.1%}  "
              f"constrained={ccon['asr_constrained']:6.1%}  "
              f"(combo{bcon:02d} {ccon['label']}, 1 query, oracle)")
        print(f"    {'UNION(15)':<16} ASR raw={u['asr_raw']:6.1%}  "
              f"constrained={u['asr_constrained']:6.1%}  "
              f"({u['mean_queries']:.1f} queries/sample)")
        print(f"  elapsed {time.time() - t0:.1f}s")

    return {
        "dataset": dataset,
        "classifier": classifier_name,
        "n_samples": n,
        "n_originals_already_benign": n_orig_benign,
        "attack_set_file": manifest["attack_set_file"],
        "corpus": manifest.get("obfuscator", "EVeilM (as released)"),
        "repair_applied": manifest.get("repair_applied", False),
        "combos": {str(k): v for k, v in per_combo.items()},
        "aggregates": aggregates,
        "elapsed_seconds": round(time.time() - t0, 1),
    }, per_sample


def _aggregate(per_combo, per_sample, names, combos, n):
    """Oracle-best configuration and the per-sample union over configurations."""
    best_raw = max(combos, key=lambda c: per_combo[c]["asr_raw"])
    best_con = max(combos, key=lambda c: per_combo[c]["asr_constrained"])

    # Union: try configurations in ascending index order, stop at first success.
    order = sorted(combos)
    hits_raw = hits_con = 0
    queries = []
    for name in names:
        q_used, done = len(order), False
        for k, combo in enumerate(order, start=1):
            if per_sample[name][combo]["evasive_constrained"]:
                q_used, done = k, True
                break
        if done:
            hits_con += 1
        queries.append(q_used)
        if any(per_sample[name][c]["evasive_raw"] for c in order):
            hits_raw += 1

    return {
        "best": {
            "best_combo": best_con,
            "best_label": label(best_con),
            "best_combo_by_raw": best_raw,
            "asr_raw": per_combo[best_raw]["asr_raw"],
            "asr_constrained": per_combo[best_con]["asr_constrained"],
            "queries_per_sample": 1.0,
            "note": "oracle: assumes the attacker knows which configuration "
                    "beats this classifier",
        },
        "union": {
            "asr_raw": hits_raw / n,
            "asr_constrained": hits_con / n,
            "mean_queries": float(np.mean(queries)),
            "max_queries": len(order),
            "note": "sample counts as evaded if any configuration evades it; "
                    "queries counted until first success, ascending combo order",
        },
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "dataset", "classifier", "strategy", "combo", "label", "n_samples",
    "asr_raw", "asr_constrained",
    "asr_raw_of_produced", "asr_constrained_of_produced",
    "produced_rate", "deployable_rate",
    "queries_per_sample", "n_size_stats", "mean_bytes_added",
    "median_bytes_added", "mean_confidence_drop",
]


def _combo_row(cell, key, c, strategy):
    """One CSV row describing a single real configuration.

    n_size_stats is the number of samples the size/confidence columns are
    computed over. It differs from n_samples whenever a configuration failed to
    emit bytecode, and those failures are not random: FuncSigTransform fails on
    the *large* contracts (median 10,473 B vs 2,488 B on Phis1), so size columns
    are not comparable across configurations without it.

    Two denominators are reported for ASR:
      asr_*              over all attack samples. A configuration that emitted
                         nothing for a contract has not evaded it, so this is
                         the problem-space number.
      asr_*_of_produced  over only the samples the configuration actually
                         emitted bytecode for. This is the denominator prior
                         work would implicitly use, and it exists so the
                         comparison cannot be dismissed as denominator-stuffing.
    """
    npro = c["n_produced"]
    return {
        "dataset": cell["dataset"], "classifier": cell["classifier"],
        "strategy": strategy, "combo": int(key), "label": c["label"],
        "n_samples": c["n_samples"],
        "asr_raw": c["asr_raw"], "asr_constrained": c["asr_constrained"],
        "asr_raw_of_produced": (c["n_evasions_raw"] / npro) if npro else "",
        "asr_constrained_of_produced": (c["n_evasions_constrained"] / npro) if npro else "",
        "produced_rate": c["produced_rate"],
        "deployable_rate": c["deployable_rate"],
        "queries_per_sample": c["queries_per_sample"],
        "n_size_stats": c["n_produced"],
        "mean_bytes_added": c["mean_bytes_added"],
        "median_bytes_added": c["median_bytes_added"],
        "mean_confidence_drop": c["mean_confidence_drop"],
    }


def cell_to_rows(cell):
    combos = cell["combos"]
    rows = [_combo_row(cell, k, c, f"eveilm_combo{int(k):02d}")
            for k, c in sorted(combos.items(), key=lambda kv: int(kv[0]))]

    b, u = cell["aggregates"]["best"], cell["aggregates"]["union"]
    # Emit the two oracle winners as separate rows, each carrying its OWN
    # configuration's numbers. A single "best" row mixing the raw-ASR winner
    # with the constrained-ASR winner attributes one configuration's score to
    # another whenever they differ (they usually do).
    braw, bcon = str(b["best_combo_by_raw"]), str(b["best_combo"])
    rows.append(_combo_row(cell, braw, combos[braw], "eveilm_best_raw"))
    rows.append(_combo_row(cell, bcon, combos[bcon], "eveilm_best_constrained"))

    rows.append({
        "dataset": cell["dataset"], "classifier": cell["classifier"],
        "strategy": "eveilm_union", "combo": "", "label": "any-of-15",
        "n_samples": cell["n_samples"],
        "asr_raw": u["asr_raw"], "asr_constrained": u["asr_constrained"],
        "produced_rate": "", "deployable_rate": "",
        "queries_per_sample": u["mean_queries"], "n_size_stats": "",
        "asr_raw_of_produced": "", "asr_constrained_of_produced": "",
        "mean_bytes_added": "", "median_bytes_added": "",
        "mean_confidence_drop": "",
    })
    return rows


def write_outputs(cells, csv_path, json_root):
    import csv

    json_root.mkdir(parents=True, exist_ok=True)
    for cell in cells:
        out = json_root / f"{cell['dataset']}__{cell['classifier']}.json"
        out.write_text(json.dumps(cell, indent=2))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r for cell in cells for r in cell_to_rows(cell)]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows -> {csv_path}")
    print(f"Per-cell JSON      -> {json_root}/")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None,
                        help="Dataset name; must exist under --baseline-root")
    parser.add_argument("--classifier", choices=ALL_CLASSIFIERS, default=None)
    parser.add_argument("--all", action="store_true",
                        help="Every dataset x classifier with an extracted baseline")
    parser.add_argument("--combos", default="all",
                        help="'all' or a comma-separated list, e.g. 1,2,4,8,15")
    parser.add_argument("--csv", default=None,
                        help="Default: results-summaries/baseline/baseline_eveilm.csv")
    parser.add_argument("--json-dir", default=None,
                        help="Default: results/baselines/eveilm")
    parser.add_argument("--save-per-sample", action="store_true",
                        help="Also dump the per-sample x per-combo verdict grid")
    parser.add_argument("--baseline-root", default=None,
                        help="Corpus root (default: data/baselines/eveilm, the "
                             "as-released artifact). Use data/baselines/eveilm_fixed "
                             "for the repaired corpus.")
    parser.add_argument("--rebuild", action="store_true",
                        help="Regenerate the CSV from already-saved per-cell JSON "
                             "without touching any classifier. Use after a "
                             "reporting-only fix.")
    args = parser.parse_args()

    combos = parse_combo_arg(args.combos)

    csv_path_ = Path(args.csv) if args.csv else \
        PROJECT_ROOT / "results-summaries" / "baseline" / "baseline_eveilm.csv"
    json_root_ = Path(args.json_dir) if args.json_dir else \
        PROJECT_ROOT / "results" / "baselines" / "eveilm"

    if args.rebuild:
        files = sorted(p for p in json_root_.glob("*.json")
                       if not p.name.endswith("__per_sample.json"))
        if not files:
            raise SystemExit(f"No per-cell JSON found in {json_root_}")
        cells = [json.loads(p.read_text()) for p in files]
        print(f"Rebuilding CSV from {len(cells)} cached cell(s) — "
              f"no classifier is loaded.")
        rows = [r for cell in cells for r in cell_to_rows(cell)]
        import csv as _csv
        csv_path_.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path_, "w", newline="") as fh:
            w = _csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {len(rows)} rows -> {csv_path_}")
        return

    if args.all:
        # Discover datasets from the chosen corpus rather than hard-coding them:
        # the released corpus covers Phis1 + Honey, the repaired one covers all
        # five, so the right list depends on --baseline-root.
        root = Path(args.baseline_root) if args.baseline_root else BASELINE_ROOT
        datasets = sorted(p.name for p in root.iterdir()
                          if p.is_dir() and (p / "manifest.json").exists())
        if not datasets:
            raise SystemExit(f"No corpora with a manifest.json under {root}")
        print(f"Datasets found in {root}: {', '.join(datasets)}")
        pairs = [(d, c) for d in datasets for c in ALL_CLASSIFIERS]
    else:
        if not args.dataset or not args.classifier:
            parser.error("give --dataset and --classifier, or --all")
        pairs = [(args.dataset, args.classifier)]

    csv_path = Path(args.csv) if args.csv else \
        PROJECT_ROOT / "results-summaries" / "baseline" / "baseline_eveilm.csv"
    json_root = Path(args.json_dir) if args.json_dir else \
        PROJECT_ROOT / "results" / "baselines" / "eveilm"

    print(f"EVeilM baseline — {len(pairs)} cell(s), {len(combos)} configurations each")

    cells = []
    for dataset, classifier_name in pairs:
        cell, per_sample = evaluate_cell(dataset, classifier_name, combos,
                                         root=Path(args.baseline_root) if args.baseline_root else None)
        cells.append(cell)
        if args.save_per_sample:
            json_root.mkdir(parents=True, exist_ok=True)
            (json_root / f"{dataset}__{classifier_name}__per_sample.json").write_text(
                json.dumps(per_sample, indent=2))

    write_outputs(cells, csv_path, json_root)


if __name__ == "__main__":
    main()
