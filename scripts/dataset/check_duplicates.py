"""Comprehensive duplicate / leakage diagnostic across all datasets.

Checks:
  (A) Intra-file duplicates (malicious, stratified benign, profile pool)
  (B) Cross-split leakage per task (train ∩ test, mal ∩ ben)
  (C) Cross-task leakage (mal_task_A ∩ ben_task_B)
  (C2) Cross-task malicious overlap (mal_task_A ∩ mal_task_B), at both
       source and split level
  (D) Profile ↔ splits overlap
  (E) Source pool dedup status (22K pool, LookAhead)
"""
import hashlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent.parent.parent / "datasets"


def _norm(bc):
    bc = bc.strip().lower()
    return bc[2:] if bc.startswith("0x") else bc


def h(bc):
    return hashlib.sha256(_norm(bc).encode()).hexdigest()


def load_hashes(p):
    if not p.exists():
        return []
    with open(p) as f:
        return [h(l) for l in f if l.strip()]


def report_intra(label, hs):
    n, u = len(hs), len(set(hs))
    dup = n - u
    flag = "  !! " if dup else "     "
    print(f"{flag}{label:<60} rows={n:>6}  unique={u:>6}  duplicates={dup}")


TASKS = [
    ("phishing1_PhishingHook", "phishing1"),
    ("phishing2_sizematched",   "phishing2"),
    ("rug_pull",               "rugpull"),
    ("ponzi",                  "ponzi"),
    ("honeypots_matched", "honeypots"),
]

STRATIFIED_BENIGN = {
    "phishing2_sizematched":   "benign_phishing2_sizematched.txt",
    "rug_pull":               "benign_rugpull_stratified.txt",
    "ponzi":                  "benign_ponzi_stratified.txt",
    "honeypots_matched":              "benign_honeypots_sizematched.txt",
}

MAL_FULL = {
    "phishing1_PhishingHook": "malicious_phishing.txt",
    "phishing2_sizematched":   "malicious_phishing2.txt",
    "rug_pull":               "rugpull_dataset.txt",
    "ponzi":                  "ponzi.txt",
    "honeypots_matched":              "malicious_honeypots.txt",
}

print("=" * 80)
print("(A) INTRA-FILE DUPLICATES")
print("=" * 80)
print("\n  Malicious files:")
for folder, _ in TASKS:
    report_intra(folder, load_hashes(DATA / folder / MAL_FULL[folder]))

print("\n  Stratified benign files:")
for folder, fn in STRATIFIED_BENIGN.items():
    report_intra(folder, load_hashes(DATA / folder / fn))

print("\n  Split files (train/test × mal/ben):")
for folder, short in TASKS:
    for split in ["train_malicious", "test_malicious", "train_benign", "test_benign"]:
        p = DATA / folder / f"{split}_{short}.txt"
        if p.exists():
            report_intra(f"{folder}/{split}_{short}.txt", load_hashes(p))

print("\n  Profile / source pools:")
report_intra("datasets/benign_profile/benign_profile_dataset.txt",
             load_hashes(DATA / "benign_profile" / "benign_profile_dataset.txt"))
# The two source pools are not shipped (LookAhead's table and a 238 MB Etherscan scrape);
# their checks run only when the CSVs are placed in datasets/.
LA_CSV = DATA / "lookahead_benign_bytecode_table.csv"
POOL_CSV = DATA / "benign_contracts_2015_2016_2017_2018_2019_2020_2021_2022_2023_unique_class_0.csv"
la_hashes = [h(b) for b in pd.read_csv(LA_CSV)["bytecode"]] if LA_CSV.exists() else None
pool_hashes = [h(b) for b in pd.read_csv(POOL_CSV)["bytecode"]] if POOL_CSV.exists() else None
for name, hs in (("LookAhead table", la_hashes), ("Etherscan pool 2015-2023", pool_hashes)):
    if hs is None:
        print(f"  {name}: not shipped, skipped")
    else:
        report_intra(name, hs)


print("\n" + "=" * 80)
print("(B) CROSS-SPLIT LEAKAGE PER TASK")
print("=" * 80)
for folder, short in TASKS:
    tr_b = set(load_hashes(DATA / folder / f"train_benign_{short}.txt"))
    te_b = set(load_hashes(DATA / folder / f"test_benign_{short}.txt"))
    tr_m = set(load_hashes(DATA / folder / f"train_malicious_{short}.txt"))
    te_m = set(load_hashes(DATA / folder / f"test_malicious_{short}.txt"))
    bb = len(tr_b & te_b)
    mm = len(tr_m & te_m)
    xx = len((tr_m | te_m) & (tr_b | te_b))
    flag = "  !! " if (bb or mm or xx) else "     "
    print(f"{flag}{folder:<30}  ben train∩test={bb:>3}  mal train∩test={mm:>3}  mal∩ben={xx:>3}")


print("\n" + "=" * 80)
print("(C) CROSS-TASK LEAKAGE  (mal of task A in ben of task B)")
print("=" * 80)
all_mal = {}
all_ben = {}
for folder, short in TASKS:
    all_mal[folder] = set(load_hashes(DATA / folder / f"train_malicious_{short}.txt")) \
                    | set(load_hashes(DATA / folder / f"test_malicious_{short}.txt"))
    all_ben[folder] = set(load_hashes(DATA / folder / f"train_benign_{short}.txt")) \
                    | set(load_hashes(DATA / folder / f"test_benign_{short}.txt"))

hdr = "mal / ben"
print(f"\n  {hdr:<26}", end="")
for folder, _ in TASKS:
    print(f"{folder[:12]:>14}", end="")
print()
for folder_a, _ in TASKS:
    print(f"  {folder_a:<26}", end="")
    for folder_b, _ in TASKS:
        n = len(all_mal[folder_a] & all_ben[folder_b])
        cell = f"{n}" if folder_a != folder_b else "-"
        print(f"{cell:>14}", end="")
    print()


print("\n" + "=" * 80)
print("(C2) CROSS-TASK MALICIOUS OVERLAP")
print("=" * 80)

# Split-level: train_mal ∪ test_mal per task
print("\n  Split-level (train_mal ∪ test_mal):\n")
hdr = "task A / task B"
print(f"  {hdr:<26}", end="")
for folder, _ in TASKS:
    print(f"{folder[:12]:>14}", end="")
print()
for folder_a, _ in TASKS:
    print(f"  {folder_a:<26}", end="")
    for folder_b, _ in TASKS:
        if folder_a == folder_b:
            cell = "-"
        else:
            n = len(all_mal[folder_a] & all_mal[folder_b])
            cell = f"{n}" if n else "."
        print(f"{cell:>14}", end="")
    print()

# Source-level: the pre-split malicious source files
print("\n  Source-level (full malicious source files):\n")
src_mal = {folder: set(load_hashes(DATA / folder / MAL_FULL[folder])) for folder, _ in TASKS}
print(f"  {hdr:<26}", end="")
for folder, _ in TASKS:
    print(f"{folder[:12]:>14}", end="")
print()
for folder_a, _ in TASKS:
    print(f"  {folder_a:<26}", end="")
    for folder_b, _ in TASKS:
        if folder_a == folder_b:
            cell = "-"
        else:
            n = len(src_mal[folder_a] & src_mal[folder_b])
            cell = f"{n}" if n else "."
        print(f"{cell:>14}", end="")
    print()


print("\n" + "=" * 80)
print("(D) PROFILE vs SPLITS")
print("=" * 80)
profile = set(load_hashes(DATA / "benign_profile" / "benign_profile_dataset.txt"))
total_split = set()
for folder, short in TASKS:
    for split in ["train_malicious", "test_malicious", "train_benign", "test_benign"]:
        total_split |= set(load_hashes(DATA / folder / f"{split}_{short}.txt"))
print(f"  profile size:   {len(profile)}")
print(f"  splits size:    {len(total_split)} (union of all 5 tasks)")
print(f"  profile ∩ splits = {len(profile & total_split)}")


print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
total_dupes = 0
for folder, fn in STRATIFIED_BENIGN.items():
    hs = load_hashes(DATA / folder / fn)
    total_dupes += len(hs) - len(set(hs))
print(f"  Total duplicates in stratified benign: {total_dupes}")
if la_hashes is not None:
    print(f"  LookAhead raw: {len(la_hashes) - len(set(la_hashes))} duplicates (as-is)")
if pool_hashes is not None:
    print(f"  22K pool raw:  {len(pool_hashes) - len(set(pool_hashes))} duplicates (as-is)")
