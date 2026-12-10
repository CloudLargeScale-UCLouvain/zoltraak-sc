"""Per-task metadata distribution across the current dataset splits.

Reports: None (pre-0.4.7), Old bzzr0 (0.4.7-0.5.x), New IPFS (>=0.6) counts
and percentages for malicious and benign samples in each task, plus the
Etherscan 2015-2023 pool and the global benign profile pool.

Usage:
    python scripts/analyze_metadata_distribution.py           # plain text
    python scripts/analyze_metadata_distribution.py --latex   # LaTeX table
"""
import argparse
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent.parent.parent / "datasets"

IPFS_SIG = "a264697066735822"
BZZR0_SIG = "a165627a7a7230"


def _norm(bc):
    bc = bc.strip().lower()
    return bc[2:] if bc.startswith("0x") else bc


def detect_metadata(bc):
    bc = _norm(bc)
    tail = bc[-400:] if len(bc) > 400 else bc
    if IPFS_SIG in tail:
        return "ipfs"
    if BZZR0_SIG in tail:
        return "bzzr0"
    return "none"


def load_txt(p):
    with open(p) as f:
        return [l.strip() for l in f if l.strip()]


def counts(bcs):
    c = {"none": 0, "bzzr0": 0, "ipfs": 0}
    for b in bcs:
        c[detect_metadata(b)] += 1
    return c, len(bcs)


# Source pool of the benign sets (238 MB Etherscan scrape): not shipped; its row is skipped if absent.
POOL_CSV = DATA / "benign_contracts_2015_2016_2017_2018_2019_2020_2021_2022_2023_unique_class_0.csv"

TASKS = [
    ("PHISHING 1", "Phishing~1", "phishing1_PhishingHook", "malicious_phishing.txt", "benign.txt",
     "Benign (PhishingHook)", "Benign (PhishingHook)"),
    ("PHISHING 2", "Phishing~2", "phishing2_sizematched", "malicious_phishing2.txt",
     "benign_phishing2_sizematched.txt", "Benign (LookAhead, stratified)",
     "Benign (LookAhead, strat.)"),
    ("RUG PULL", "Rug pull", "rug_pull", "rugpull_dataset.txt",
     "benign_rugpull_stratified.txt", "Benign (Etherscan 22K, stratified)",
     "Benign (Etherscan, strat.)"),
    ("PONZI", "Ponzi", "ponzi", "ponzi.txt",
     "benign_ponzi_stratified.txt", "Benign (Etherscan 22K, stratified)",
     "Benign (Etherscan, strat.)"),
    ("HONEYPOTS", "Honeypot", "honeypots_matched", "malicious_honeypots.txt",
     "benign_honeypots_sizematched.txt", "Benign (Etherscan 22K, stratified)",
     "Benign (Etherscan, strat.)"),
]


def print_plain():
    def line(label, bcs):
        c, n = counts(bcs)
        if n == 0:
            return
        def cell(k):
            return f"{c[k]:>4} ({c[k]/n*100:>3.0f}%)"
        print(f"    {label:<38} {n:>6}     {cell('none'):>11}   "
              f"{cell('bzzr0'):>11}   {cell('ipfs'):>11}")

    print("Solidity metadata in bytecode: None (pre-0.4.7), Old bzzr0 "
          "(0.4.7-0.5.x), New IPFS (>=0.6)\n")
    header = (f"    {'Dataset':<38} {'n':>6}     {'None':>11}   "
              f"{'Old bzzr0':>11}   {'New IPFS':>11}")
    print(header)
    print("    " + "-" * (len(header) - 4))

    for title, _, folder, mal_f, ben_f, ben_label, _ in TASKS:
        print(f"\n  {title}")
        line("Malicious", load_txt(DATA / folder / mal_f))
        line(ben_label, load_txt(DATA / folder / ben_f))

    print("\n  POOLS / PROFILES")
    if POOL_CSV.exists():
        line("Etherscan pool 2015-2023 (full)", pd.read_csv(POOL_CSV)["bytecode"].tolist())
    else:
        print("    Etherscan pool 2015-2023: not shipped, skipped")
    line("Benign byte/opcode profile (2000)",
         load_txt(DATA / "benign_profile" / "benign_profile_dataset.txt"))


def _fmt_int(n):
    return f"{n:,}".replace(",", "{,}")


def _fmt_cell(c, total):
    if total == 0:
        return "--"
    return f"{_fmt_int(c)} ({c/total*100:.0f}\\%)"


def _row(label_col1, label_col2, n, c):
    return (f" & {label_col2:<28} & {_fmt_int(n):>8} & "
            f"{_fmt_cell(c['none'], n):>16} & "
            f"{_fmt_cell(c['bzzr0'], n):>16} & "
            f"{_fmt_cell(c['ipfs'], n):>18} \\\\")


def print_latex():
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\footnotesize")
    print(r"\setlength{\tabcolsep}{4pt}")
    print(r"\renewcommand{\arraystretch}{1.05}")
    print(r"\begin{tabular}{ll r rrr}")
    print(r"\toprule")
    print(r"\textbf{Task} & \textbf{Set} & \textbf{n} & "
          r"\textbf{None} & \textbf{bzzr0} & \textbf{IPFS} \\")
    print(r"\midrule")

    for _, task_tex, folder, mal_f, _, _, ben_label_tex in TASKS:
        c_m, n_m = counts(load_txt(DATA / folder / mal_f))
        c_b, n_b = counts(load_txt(DATA / folder /
                                   [t for t in TASKS if t[2] == folder][0][4]))
        print(rf"\multirow{{2}}{{*}}{{{task_tex}}}")
        print(_row(task_tex, "Malicious", n_m, c_m))
        print(_row(task_tex, ben_label_tex, n_b, c_b))
        print(r"\midrule")

    c_bp, n_bp = counts(load_txt(DATA / "benign_profile" /
                                 "benign_profile_dataset.txt"))
    if POOL_CSV.exists():
        c_p, n_p = counts(pd.read_csv(POOL_CSV)["bytecode"].tolist())
        print(rf"\multicolumn{{2}}{{l}}{{Etherscan pool 2015--2023}} & "
              rf"{_fmt_int(n_p)} & {_fmt_cell(c_p['none'], n_p)} & "
              rf"{_fmt_cell(c_p['bzzr0'], n_p)} & {_fmt_cell(c_p['ipfs'], n_p)} \\")
    else:
        print("% Etherscan pool 2015--2023: not shipped, row skipped")
    print(rf"\multicolumn{{2}}{{l}}{{Benign byte / opcode profile}} & "
          rf"{_fmt_int(n_bp)} & {_fmt_cell(c_bp['none'], n_bp)} & "
          rf"{_fmt_cell(c_bp['bzzr0'], n_bp)} & {_fmt_cell(c_bp['ipfs'], n_bp)} \\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Solidity metadata-format distribution per task and for "
          r"the source pools. "
          r"\emph{None}: no metadata (solc $<$ 0.4.7). "
          r"\emph{bzzr0}: Swarm hash (solc 0.4.7--0.5.x). "
          r"\emph{IPFS}: IPFS CBOR (solc $\geq$ 0.6). "
          r"Benign sets for the four stratified tasks match the malicious "
          r"distribution exactly. Phishing~1 retains the published PhishingHook "
          r"benign. The global benign profile (2{,}000 bytecodes) is drawn "
          r"from LookAhead + Etherscan 2015--2023, disjoint from every "
          r"train/test split.}")
    print(r"\label{tab:metadata-distribution}")
    print(r"\end{table}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true",
                    help="emit a LaTeX table instead of plain text")
    args = ap.parse_args()
    if args.latex:
        print_latex()
    else:
        print_plain()


if __name__ == "__main__":
    main()
