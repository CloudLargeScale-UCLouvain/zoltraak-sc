"""Classify each unique recompiled runtime with the 6 models of its dataset.

usage: classify_unique.py <code_root> <runtimes.jsonl> <out.jsonl> [--chunk N]
  out rows: dataset, sha, model, is_malicious, confidence
"""
import argparse
import collections
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code_root")
    ap.add_argument("runtimes")
    ap.add_argument("out")
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()
    sys.path.insert(0, a.code_root)
    from classifiers.factory import Classifier
    from core.dataset_registry import ALL_CLASSIFIERS, model_kwargs_for

    by_ds = collections.defaultdict(list)
    for r in map(json.loads, open(a.runtimes)):
        by_ds[r["dataset"]].append((r["sha"], r["runtime"]))
    with open(a.out, "w") as out:
        for ds, items in by_ds.items():
            for clf in ALL_CLASSIFIERS:
                model = Classifier.create(clf, **model_kwargs_for(clf, ds))
                for i in range(0, len(items), a.chunk):
                    part = items[i:i + a.chunk]
                    for (sha, _), (is_mal, conf) in zip(part, model.predict_batch([rt for _, rt in part])):
                        out.write(json.dumps({"dataset": ds, "sha": sha, "model": clf,
                                              "is_malicious": bool(is_mal), "confidence": float(conf)}) + "\n")
                    out.flush()
                print(f"{ds} {clf}: {len(items)} runtimes", flush=True)


if __name__ == "__main__":
    main()
