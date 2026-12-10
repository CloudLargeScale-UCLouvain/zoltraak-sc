"""Pick the attack targets: test-set attack contracts the hybrid model flags (KNN prediction 1),
and check that LookAhead's pipeline re-run here reproduces what the model scored.

Checks per contract: re-extracted Gigahorse features equal the stored ones, the stored labelled
text is the re-extracted text with only addresses replaced, and the full model gives the same
KNN probability on the rebuilt row as on the stored row (test_scores.csv).

usage (from the repository root): python lookahead/prep_samples.py <model_dir> <attacks.json> <out samples.json> <workers>
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")
from la_lookahead import GH_FEATURES, LookAheadClassifier, LookAheadModel, extract, label_map
from evm.disassembler import normalize_hex

model_dir, attacks, out, workers = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3], int(sys.argv[4])
work = Path(out).parent / "prep_work"
scores = pd.read_csv(model_dir / "test_scores.csv")
test_attacks = scores[scores.tag == 1]
targets = test_attacks[test_attacks["KNN Classifier"] == 1]
print(f"test attacks {len(test_attacks)}, flagged by KNN {len(targets)}", flush=True)


def run(addr):
    a = attacks[addr]
    feats, text, secs = extract(normalize_hex(a["bytecode"]), addr, a["block"], work / addr, a["chain"])
    return addr, feats, text, secs


with Pool(workers) as pool:
    extracted = pool.map(run, list(targets.contract_address))

model = LookAheadModel(model_dir)
clf = LookAheadClassifier(model, work / "unused")
samples = []
for addr, feats, text, secs in extracted:
    a, ref = attacks[addr], targets.set_index("contract_address").loc[addr]
    s = {"address": addr, "chain": a["chain"], "block": a["block"], "bytecode": normalize_hex(a["bytecode"]),
         "row": a["row"], "extract_secs": round(secs, 2), "stored_knn_proba": float(ref.knn_proba)}
    s["features_match"] = feats is not None and all(
        float(x) == float(a["row"][f]) for f, x in zip(GH_FEATURES, feats))
    labels = label_map(text, a["row"]["output_text_replaced"]) if text is not None else None
    s["text_aligned"] = labels is not None
    s["labels"] = labels or {}
    if s["features_match"] and s["text_aligned"]:
        clf.set_sample(s)
        row = clf.row_for(s["bytecode"], feats, text)
        s["bytecodeLen_match"] = row["contract_bytecodeLen"] == a["row"]["contract_bytecodeLen"]
        s["rebuilt_knn_proba"] = model.score(row)[2]
        s["stored_row_knn_proba"] = model.score(dict(a["row"]))[2]
    s["usable"] = bool(s["features_match"] and s["text_aligned"] and s.get("bytecodeLen_match")
                       and s.get("rebuilt_knn_proba") == s["stored_knn_proba"]
                       and s["extract_secs"] <= 70)
    samples.append(s)
    print(addr, a["chain"], {k: s.get(k) for k in ("features_match", "text_aligned", "bytecodeLen_match",
          "stored_knn_proba", "stored_row_knn_proba", "rebuilt_knn_proba", "extract_secs", "usable")}, flush=True)

json.dump(samples, open(out, "w"))
print("usable", sum(s["usable"] for s in samples), "of", len(samples))
