"""Size-confound audit: how well does bytecode length alone predict the label?

For each dataset we fit a single-threshold rule ("size < t => malicious", with the
direction free to flip) on the *training* split and report its accuracy on the
*test* split, alongside AUC of size as a score. A dataset where this ruler scores
well is one where a classifier can reach high accuracy without learning anything
about behavior -- and where our attack could evade simply by padding.

Usage:
    python3 scripts/dataset/size_ruler.py            # table
    python3 scripts/dataset/size_ruler.py --latex    # LaTeX rows for App. G
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.dataset_registry import DATASETS, dataset_paths


def lengths(path):
    """Bytecode lengths in bytes, one contract per line (hex, optional 0x)."""
    out = []
    for line in Path(path).read_text().splitlines():
        h = line.strip()
        if not h:
            continue
        if h.startswith(("0x", "0X")):
            h = h[2:]
        out.append(len(h) // 2)
    return out


def best_threshold(mal, ben):
    """Threshold maximizing training accuracy, with the direction free to flip.

    Returns (t, flip, acc). `flip` False means "size < t => malicious".
    Direction must be free: on rug_pull the malicious contracts are the *larger*
    ones, and a fixed-direction search scores that dataset backwards.
    """
    xs = sorted(set(mal + ben))
    cands = [(a + b) / 2 for a, b in zip(xs, xs[1:])] or [xs[0]]
    n = len(mal) + len(ben)
    best = (cands[0], False, 0.0)
    for t in cands:
        correct = sum(1 for x in mal if x < t) + sum(1 for x in ben if x >= t)
        for flip in (False, True):
            acc = (n - correct) / n if flip else correct / n
            if acc > best[2]:
                best = (t, flip, acc)
    return best


def apply_threshold(mal, ben, t, flip):
    correct = sum(1 for x in mal if x < t) + sum(1 for x in ben if x >= t)
    if flip:
        correct = len(mal) + len(ben) - correct
    return correct / (len(mal) + len(ben))


def auc(mal, ben):
    """P(benign < malicious) + 0.5 P(tie): AUC of 'larger => malicious'.

    0.5 means size carries no signal; distance from 0.5 in either direction means
    a length threshold separates the classes.
    """
    ben_sorted = sorted(ben)
    total = 0.0
    from bisect import bisect_left, bisect_right
    for x in mal:
        lo = bisect_left(ben_sorted, x)
        hi = bisect_right(ben_sorted, x)
        total += lo + 0.5 * (hi - lo)
    return total / (len(mal) * len(ben))


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true", help="emit LaTeX table rows")
    args = ap.parse_args()

    rows = []
    for ds in DATASETS:
        p = dataset_paths(ds)
        tr_m, tr_b = lengths(p["train_malicious"]), lengths(p["train_benign"])
        te_m, te_b = lengths(p["test_malicious"]), lengths(p["test_benign"])
        t, flip, tr_acc = best_threshold(tr_m, tr_b)
        # Two variants, and the difference matters when quoting them:
        #   holdout -- threshold fitted on train, scored on test. The honest
        #              accuracy of a ruler an attacker could actually build.
        #   oracle  -- threshold fitted on the test split itself, i.e. the best
        #              any length threshold could possibly do. This is the one to
        #              quote in a self-audit: it is an upper bound, so it cannot
        #              be dismissed as a badly fitted threshold.
        _, _, oracle = best_threshold(te_m, te_b)
        rows.append({
            "dataset": ds,
            "t": t, "flip": flip,
            "train_acc": tr_acc,
            "holdout_acc": apply_threshold(te_m, te_b, t, flip),
            "oracle_acc": oracle,
            "auc": auc(te_m, te_b),
            "med_mal": median(te_m), "med_ben": median(te_b),
            "n_test": len(te_m) + len(te_b),
        })

    if args.latex:
        for r in rows:
            print(f"{r['dataset']:24s} & {r['med_mal']:.0f} & {r['med_ben']:.0f} "
                  f"& {r['auc']:.3f} & {r['oracle_acc']*100:.1f} \\\\")
        return

    print(f"{'dataset':24s} {'n_test':>7s} {'thr':>8s} {'dir':>10s} "
          f"{'train':>7s} {'holdout':>8s} {'ORACLE':>7s} {'AUC':>7s} "
          f"{'med M':>7s} {'med B':>7s}")
    for r in rows:
        d = "big=>mal" if r["flip"] else "small=>mal"
        print(f"{r['dataset']:24s} {r['n_test']:7d} {r['t']:8.0f} {d:>10s} "
              f"{r['train_acc']*100:6.1f}% {r['holdout_acc']*100:7.1f}% "
              f"{r['oracle_acc']*100:6.1f}% {r['auc']:7.3f} "
              f"{r['med_mal']:7.0f} {r['med_ben']:7.0f}")


if __name__ == "__main__":
    main()
