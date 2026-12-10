"""Share of the attack set each classifier labels benign after recompilation (paper §5, RQ1).

A contract is evaded if at least one compiled configuration other than the control (deployed build,
optimizer as deployed) is classified benign. Every job is in the attack set, so all six classifiers
detect its original.

usage: summarize.py <out_dir of recompile_versions.py> <classified.jsonl> <out.csv>
"""
import collections
import csv
import json
import os
import sys

MODELS = ["opcode_histogram", "forta_ngram", "cnn_bytecode", "eca_efficientnet", "gcn_cfg", "gat_cfg"]


def main(vdir, classified, out_path):
    variants = collections.defaultdict(list)
    for r in map(json.loads, open(os.path.join(vdir, "variants.jsonl"))):
        if r["status"] == "ok" and not (r["version"] == "deployed" and r["optimizer"] == "as_deployed"):
            variants[r["dataset"], r["id"]].append(r["sha"])
        else:
            variants[r["dataset"], r["id"]]
    pred = {(r["dataset"], r["sha"], r["model"]): r["is_malicious"] for r in map(json.loads, open(classified))}
    rows = []
    for ds in sorted({d for d, _ in variants}):
        keys = [k for k in variants if k[0] == ds]
        for model in MODELS:
            evaded = sum(any(not pred[ds, sha, model] for sha in variants[k]) for k in keys)
            rows.append({"dataset": ds, "model": model, "contracts": len(keys), "evaded": evaded,
                         "evaded_pct": round(100 * evaded / len(keys), 1)})
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:24s} {r['model']:17s} {r['evaded']:3d}/{r['contracts']:3d} {r['evaded_pct']:5.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:4])
