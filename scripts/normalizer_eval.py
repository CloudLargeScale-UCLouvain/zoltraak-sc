#!/usr/bin/env python3
"""Evaluate the bytecode normalizer (evm/normalizer.py) in front of the current models.

  prepare  normalize a dataset's four train/test files into <out>/datasets/<ds>/.
  train    train one classifier (or all) on those files into <out>/models/<ds>/<clf>/;
           models/ is never written.
  clean    normalize a dataset's test set; equivalence screen on every contract
           (verify_equivalent, default and with 2 random-argument calldatas per
           selector); clean accuracy of the six models on raw vs normalized input.
  evasive  non-adaptive: normalize the stored evasive outputs of one
           (dataset, classifier) and re-classify them; ASR that remains per run.
  single   apply each active transform once to every attack-set original (proof
           fixup installed, as in the grid) and record whether normalizing the
           result gives back the normalized original byte for byte.
  --retrained (clean, evasive): use the models from `train` instead of models/;
           output goes to clean_retrained/ and evasive_retrained/.
  report   aggregate the JSON written by the three commands into CSV tables.

Usage:
  python scripts/normalizer_eval.py clean   --dataset ponzi --workers 8
  python scripts/normalizer_eval.py evasive --dataset ponzi --classifier gcn_cfg --workers 8
  python scripts/normalizer_eval.py single  --dataset ponzi --workers 8
  python scripts/normalizer_eval.py report
Output goes to results-normalizer/ (or --out).
"""
import argparse, json, os, random, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASETS = ["phishing1_PhishingHook", "phishing2_sizematched", "rug_pull", "ponzi", "honeypots_matched"]
AGENTS = ["random_soft", "mab_soft", "ga_soft", "ga_hard"]


def _lines(path):
    from evm.disassembler import normalize_hex
    return [normalize_hex(l.strip()) for l in open(path) if l.strip()]


def _norm_one(args):
    """Worker: normalize one bytecode and run the equivalence screen on it."""
    bc, screen_random = args
    from evm.normalizer import normalize
    from evm.mini_evm import verify_equivalent
    t = time.time()
    try:
        out, info = normalize(bc)
    except Exception as e:                     # report, keep the raw input
        out, info = bc, {"status": f"error: {e!r}"}
    info["seconds"] = round(time.time() - t, 3)
    info["screen"] = out == bc or verify_equivalent(bc, out)
    if screen_random:
        info["screen_random2"] = out == bc or verify_equivalent(bc, out, random_args=2)
    return out, info


def _normalize_all(bcs, workers, screen_random=False):
    with Pool(workers) as pool:
        return pool.map(_norm_one, [(b, screen_random) for b in bcs], chunksize=1)


def _classifier(name, ds, a):
    from classifiers.factory import Classifier
    from core.dataset_registry import model_kwargs_for
    if a.retrained:
        return Classifier.create_from_dir(name, str(Path(a.out) / "models" / ds / name))
    return Classifier.create(name, **model_kwargs_for(name, ds))


def _suffix(a):
    return "_retrained" if a.retrained else ""


def _norm_paths(a):
    from core.dataset_registry import dataset_paths
    d = Path(a.out) / "datasets" / a.dataset
    return {k: str(d / Path(v).name) for k, v in dataset_paths(a.dataset).items()}


def cmd_prepare(a):
    from core.dataset_registry import dataset_paths
    report = {}
    for split, src in dataset_paths(a.dataset).items():
        bcs = _lines(src)
        res = _normalize_all(bcs, a.workers)
        dst = Path(_norm_paths(a)[split])
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w") as f:
            for o, _ in res:
                f.write(o + "\n")
        infos = [i for _, i in res]
        report[split] = {"n": len(bcs), "changed": sum(o != b for (o, _), b in zip(res, bcs)),
                         "status": Counter(i["status"].split(":")[0] for i in infos),
                         "screen_fail": sum(not i["screen"] for i in infos)}
        print(split, report[split], flush=True)
    json.dump(report, open(Path(_norm_paths(a)["train_benign"]).parent / "prepare_report.json", "w"), indent=1)


def cmd_train(a):
    from core.dataset_registry import ALL_CLASSIFIERS
    paths = _norm_paths(a)
    for name in (ALL_CLASSIFIERS if a.classifier in (None, "all") else [a.classifier]):
        out_dir = str(Path(a.out) / "models" / a.dataset / name)
        print(f"=== train {name} on normalized {a.dataset} -> {out_dir}", flush=True)
        if name == "opcode_histogram":
            from classifiers.opcode_histogram.train import train
            train(output_dir_override=out_dir, dataset_paths=paths)
        elif name == "forta_ngram":
            from classifiers.forta_ngram.train import train
            train(output_dir_override=out_dir, dataset_paths=paths)
        elif name in ("cnn_bytecode", "eca_efficientnet"):
            if name == "cnn_bytecode":
                from classifiers.cnn_bytecode.train import train
            else:
                from classifiers.eca_efficientnet.train import train
            train(["--train-benign", paths["train_benign"], "--train-malicious", paths["train_malicious"],
                   "--test-benign", paths["test_benign"], "--test-malicious", paths["test_malicious"],
                   "--output-dir", out_dir])
        else:
            from classifiers.cfg_gnn.train import train
            train(model_type=name[:3], output_dir_override=out_dir, dataset_paths=paths)


def _predict(clf, bcs, chunk=64):
    """Chunked so a GPU batch fits in memory; same predictions as one big batch."""
    return [bool(m) for k in range(0, len(bcs), chunk) for m, _ in clf.predict_batch(bcs[k:k + chunk])]


def _metrics(pred, labels):
    tp = sum(p and l for p, l in zip(pred, labels))
    tn = sum(not p and not l for p, l in zip(pred, labels))
    fp = sum(p and not l for p, l in zip(pred, labels))
    fn = sum(not p and l for p, l in zip(pred, labels))
    return {"acc": (tp + tn) / len(labels), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "tpr": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn)}


def cmd_clean(a):
    from core.dataset_registry import ALL_CLASSIFIERS, dataset_paths
    paths = dataset_paths(a.dataset)
    ben, mal = _lines(paths["test_benign"]), _lines(paths["test_malicious"])
    bcs, labels = ben + mal, [0] * len(ben) + [1] * len(mal)
    t = time.time()
    res = _normalize_all(bcs, a.workers, screen_random=True)
    norm = [o for o, _ in res]
    infos = [i for _, i in res]
    out = Path(a.out) / ("clean" + _suffix(a))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.dataset}_normalized.jsonl", "w") as f:
        for k, (bc, info) in enumerate(zip(norm, infos)):
            f.write(json.dumps({"k": k, "label": labels[k], "info": info, "normalized": bc}) + "\n")
    summary = {
        "dataset": a.dataset, "n": len(bcs), "normalize_seconds": round(time.time() - t, 1),
        "status": Counter(i["status"].split(":")[0] for i in infos),
        "changed": sum(o != b for o, b in zip(norm, bcs)),
        "screen_fail": sum(not i["screen"] for i in infos),
        "screen_random2_fail": sum(not i["screen_random2"] for i in infos),
        "bytes_in": sum(i.get("size_in", 0) for i in infos),
        "bytes_out": sum(i.get("size_out", 0) for i in infos),
        "rule_counts": dict(sum((Counter(i.get("counts", {})) for i in infos), Counter())),
        "models": {},
    }
    for name in ALL_CLASSIFIERS:
        clf = _classifier(name, a.dataset, a)
        raw, nrm = _predict(clf, bcs), _predict(clf, norm)
        summary["models"][name] = {"raw": _metrics(raw, labels), "normalized": _metrics(nrm, labels),
                                   "label_flips": sum(x != y for x, y in zip(raw, nrm))}
        print(f"{a.dataset} {name}: acc raw {summary['models'][name]['raw']['acc']:.4f} "
              f"normalized {summary['models'][name]['normalized']['acc']:.4f}", flush=True)
    json.dump(summary, open(out / f"{a.dataset}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}, indent=1))


def _run_dirs(root, ds, clf):
    d = Path(root) / ds / clf
    return sorted(p for p in d.iterdir() if p.is_dir() and p.name.startswith("run_"))


def cmd_evasive(a):
    orig = _lines(ROOT / "models" / a.dataset / "test_common_correct_malicious.txt")
    names = [f"testmal_{i:04d}" for i in
             json.load(open(ROOT / "models" / a.dataset / "test_common_correct_indices.json"))]
    clf = _classifier(a.classifier, a.dataset, a)
    norm_orig = None
    cache = Path(a.out) / "evasive" / a.dataset / a.classifier   # normalized bytecodes, shared
    out = Path(a.out) / ("evasive" + _suffix(a)) / a.dataset / a.classifier
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for run in _run_dirs(a.runs_root, a.dataset, a.classifier):
        if (out / f"{run.name}.json").exists() and not a.force:
            continue
        summ = json.load(open(run / "summary.json"))
        per = json.load(open(run / "results.json"))
        ev = _lines(run / "evasive_bytecodes.txt") if (run / "evasive_bytecodes.txt").exists() else []
        assert len(ev) == sum(bool(r["evasive"]) for r in per), run
        assert [r["name"] for r in per] == names[:len(per)], run
        if norm_orig is None:                     # same originals for every run of the cell
            res = _normalize_all(orig, a.workers)
            norm_orig = [o for o, _ in res]
            orig_det = _predict(clf, norm_orig)
        idx = [i for i, r in enumerate(per) if r["evasive"]]
        cached = cache / f"{run.name}.normalized.jsonl"
        if cached.exists():
            res = [(d["normalized"], d["info"]) for d in map(json.loads, open(cached))]
            assert len(res) == len(ev), cached
        else:
            res = _normalize_all(ev, a.workers) if ev else []
            with open(cached, "w") as f:
                for o, info in res:
                    f.write(json.dumps({"info": info, "normalized": o}) + "\n")
        norm_ev = [o for o, _ in res]
        pred = _predict(clf, norm_ev) if ev else []
        rows = []
        for j, i in enumerate(idx):
            info = res[j][1]
            rows.append({"name": per[i]["name"], "transforms": per[i].get("transforms_applied", []),
                         "status": info["status"], "screen": info["screen"],
                         "size_in": info.get("size_in"), "size_out": info.get("size_out"),
                         "orig_size_norm": len(norm_orig[i]) // 2,
                         "same_as_normalized_original": norm_ev[j] == norm_orig[i],
                         "still_evades": not pred[j], "orig_norm_detected": orig_det[i]})
        n_att = summ["n_attacked"]
        det = [i for i in range(len(per)) if orig_det[i]]
        row = {
            "dataset": a.dataset, "classifier": a.classifier, "run": run.name,
            "agent": f"{summ['agent']}_{'hard' if summ['hard_label'] else 'soft'}", "seed": summ["seed"],
            "n_attacked": n_att, "n_evasive": len(ev),
            "asr_stored": len(ev) / n_att,
            "asr_normalized": sum(r["still_evades"] for r in rows) / n_att,
            "n_orig_norm_detected": len(det),
            "asr_normalized_on_detected": (sum(r["still_evades"] and r["orig_norm_detected"] for r in rows)
                                           / max(1, len(det))),
            "n_same_as_normalized_original": sum(r["same_as_normalized_original"] for r in rows),
            "n_screen_fail": sum(not r["screen"] for r in rows),
            "status": Counter(r["status"].split(":")[0] for r in rows),
            "samples": rows,
        }
        json.dump(row, open(out / f"{run.name}.json", "w"), indent=1)
        print(f"{a.dataset} {a.classifier} {run.name}: ASR {row['asr_stored']:.3f} -> "
              f"{row['asr_normalized']:.3f}; same as normalized original "
              f"{row['n_same_as_normalized_original']}/{len(ev)}", flush=True)


def _single_one(args):
    """Worker: apply transform `name` once to `bc` the way an agent does, then normalize."""
    k, bc, name, seed = args
    import evm.proof_fixup as pf
    pf.install()
    from agents.chain_finalize import TrackedChain, capture_chain_step
    from evm.normalizer import normalize
    from evm.validator import EVM_MAX_SIZE
    from transforms.base import get_transform
    random.seed(seed)
    chain = TrackedChain(bc)
    try:
        with capture_chain_step() as cap:
            new, _ = get_transform(name).apply(bc, budget=EVM_MAX_SIZE - len(bc) // 2)
    except Exception as e:
        return {"k": k, "transform": name, "outcome": f"apply_error: {e!r}"}
    if new == bc or len(new) // 2 > EVM_MAX_SIZE:
        return {"k": k, "transform": name, "outcome": "no_change"}
    _, final, ok = chain.trial_step(cap, new)
    if not ok:
        return {"k": k, "transform": name, "outcome": "gate_rejected"}
    n_orig, _ = normalize(bc)
    n_new, info = normalize(final)
    return {"k": k, "transform": name, "status": info["status"],
            "outcome": "undone" if n_new == n_orig else "not_undone",
            "size_orig_norm": len(n_orig) // 2, "size_transformed": len(final) // 2,
            "size_transformed_norm": len(n_new) // 2}


def cmd_single(a):
    from core.config import Config
    orig = _lines(ROOT / "models" / a.dataset / "test_common_correct_malicious.txt")
    jobs = [(k, bc, t, 1000 * k + n) for k, bc in enumerate(orig)
            for n, t in enumerate(Config.active_transforms())]
    with Pool(a.workers) as pool:
        rows = pool.map(_single_one, jobs, chunksize=1)
    out = Path(a.out) / "single"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.dataset}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    c = Counter((r["transform"], r["outcome"].split(":")[0]) for r in rows)
    for t in Config.active_transforms():
        print(t, {o: n for (tt, o), n in c.items() if tt == t})


def cmd_report(a):
    import csv
    out = Path(a.out)
    with open(out / "clean_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "classifier", "n", "acc_raw", "acc_norm", "tpr_raw", "tpr_norm",
                    "fpr_raw", "fpr_norm", "label_flips", "changed", "frozen_dests", "frozen_code",
                    "verify_failed", "screen_fail", "screen_random2_fail"])
        for p in sorted(out.glob("clean*/*.json")):
            s = json.load(open(p))
            for name, m in s["models"].items():
                w.writerow([s["dataset"], name + ("_retrained" if "retrained" in p.parent.name else ""), s["n"], f"{m['raw']['acc']:.4f}", f"{m['normalized']['acc']:.4f}",
                            f"{m['raw']['tpr']:.4f}", f"{m['normalized']['tpr']:.4f}",
                            f"{m['raw']['fpr']:.4f}", f"{m['normalized']['fpr']:.4f}", m["label_flips"],
                            s["changed"], s["status"].get("dests_frozen", 0), s["status"].get("code_frozen", 0),
                            s["status"].get("verify_failed", 0), s["screen_fail"], s["screen_random2_fail"]])
    runs = [dict(json.load(open(p)), models=p.parts[-4]) for p in sorted(out.glob("evasive*/*/*/run_*.json"))]
    if runs:
        with open(out / "evasive_per_run.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["models", "dataset", "classifier", "agent", "seed", "n_attacked", "asr_stored", "asr_normalized",
                        "asr_normalized_on_detected", "n_evasive", "n_same_as_normalized_original", "n_screen_fail"])
            for r in runs:
                w.writerow([r["models"], r["dataset"], r["classifier"], r["agent"], r["seed"], r["n_attacked"],
                            f"{r['asr_stored']:.4f}", f"{r['asr_normalized']:.4f}",
                            f"{r['asr_normalized_on_detected']:.4f}", r["n_evasive"],
                            r["n_same_as_normalized_original"], r["n_screen_fail"]])
    singles = [json.loads(l) for p in sorted((out / "single").glob("*.jsonl")) for l in open(p)]
    if singles:
        c = Counter((r["transform"], r["outcome"].split(":")[0]) for r in singles)
        outcomes = sorted({o for _, o in c})
        with open(out / "single_transform.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["transform"] + outcomes)
            for t in sorted({t for t, _ in c}):
                w.writerow([t] + [c[(t, o)] for o in outcomes])
    print("wrote", *[p.name for p in out.glob("*.csv")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "train", "clean", "evasive", "single", "report"])
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--classifier")
    ap.add_argument("--runs-root", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "results-normalizer"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true", help="redo runs that already have output")
    ap.add_argument("--retrained", action="store_true", help="use the models trained by `train`")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "clean": cmd_clean, "evasive": cmd_evasive, "single": cmd_single, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
