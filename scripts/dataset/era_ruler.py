"""Era-confound audit: how well does the compiler-metadata trailer alone predict the label?

Companion to size_ruler.py. Closing the size confound can silently open this one:
drawing benign contracts purely on length skews the compiler mix, and the presence
and flavour of the Solidity CBOR trailer is itself trivially learnable.

PROTOCOL (this is the one the paper's "Era Ruler" column uses, and it differs
from size_ruler.py -- do not mix them):

  * 3 bins, keyed on trailer FORMAT only: bzzr0 (0.4.7-0.5.x, also bzzr1),
    ipfs (0.6+), none (pre-0.4.7 or stripped).
  * Each bin is assigned to its MAJORITY class, chosen on the TEST SPLIT itself.
  * Accuracy = sum over bins of max(n_malicious, n_benign) / n_total.

Two deliberate choices, both of which change the number:

  1. Majority-on-test, not fit-on-train. size_ruler.py fits its threshold on the
     training split and scores the test split -- an honest generalisation
     estimate. This ruler instead reads the answer off the test split, which
     makes it an UPPER BOUND on what the feature alone could buy a classifier.
     That is the point: a low upper bound is evidence of absence.
  2. Format only, NOT format+solc-version. Adding the version key splits bzzr0
     into sparse sub-bins that the majority rule then overfits: rug_pull scores
     54.3% on format and 67.0% on format|version, and the latter is measuring
     bin sparsity, not a learnable shortcut.

Reproduces the published column: Phis-2 56.7, Rug 54.3, Ponzi 53.3.

Usage:
    python3 scripts/dataset/era_ruler.py
    python3 scripts/dataset/era_ruler.py --split full     # both splits pooled
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.dataset_registry import dataset_paths

PAPER_TASKS = ["phishing1_PhishingHook", "phishing2_sizematched",
               "rug_pull", "ponzi", "honeypots_matched"]


def load(path):
    out = []
    for line in Path(path).read_text().splitlines():
        h = line.strip()
        if not h:
            continue
        out.append(h[2:].lower() if h.lower().startswith("0x") else h.lower())
    return out


def trailer_format(bc):
    """bzzr0 / ipfs / none, read from the last 100 bytes of the bytecode."""
    tail = bc[-200:]
    if "627a7a723058" in tail or "627a7a723158" in tail:   # bzzr0, bzzr1
        return "bzzr0"
    if "69706673" in tail:                                  # ipfs
        return "ipfs"
    return "none"


def era_ruler(mal, ben):
    cm, cb = Counter(map(trailer_format, mal)), Counter(map(trailer_format, ben))
    correct = sum(max(cm[k], cb[k]) for k in set(cm) | set(cb))
    return 100.0 * correct / (len(mal) + len(ben))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test", "full"], default="test",
                    help="test = the published column; full = both splits pooled")
    ap.add_argument("--datasets", nargs="*", default=PAPER_TASKS)
    a = ap.parse_args()

    print(f"{'dataset':<26}{'era ruler %':>12}   bin counts (mal | ben)")
    for ds in a.datasets:
        p = dataset_paths(ds)
        if a.split == "test":
            mal, ben = load(p["test_malicious"]), load(p["test_benign"])
        else:
            mal = load(p["train_malicious"]) + load(p["test_malicious"])
            ben = load(p["train_benign"]) + load(p["test_benign"])
        cm, cb = Counter(map(trailer_format, mal)), Counter(map(trailer_format, ben))
        bins = " ".join(f"{k}:{cm[k]}|{cb[k]}" for k in ("bzzr0", "ipfs", "none")
                        if cm[k] or cb[k])
        print(f"{ds:<26}{era_ruler(mal, ben):>12.1f}   {bins}")
    print("\n50.0 = chance. This is an upper bound (majority read off the test "
          "split), so a value near 50 is evidence the feature carries no signal.")


if __name__ == "__main__":
    main()
