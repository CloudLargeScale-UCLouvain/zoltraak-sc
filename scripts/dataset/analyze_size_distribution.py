"""Per-task bytecode size distribution: malicious vs corresponding benign.

Mirrors the malicious/benign pairing used by `analyze_metadata_distribution.py`.

Usage:
    python scripts/dataset/analyze_size_distribution.py            # plain text
    python scripts/dataset/analyze_size_distribution.py --latex    # LaTeX table body
"""
import argparse
import statistics
from pathlib import Path

DATA = Path(__file__).parent.parent.parent / "datasets"

EIP_170 = 24576

TASKS = [
    ("Phishing 1", "phishing1_PhishingHook", "malicious_phishing.txt", "benign.txt"),
    ("Phishing 2", "phishing2_sizematched", "malicious_phishing2.txt", "benign_phishing2_sizematched.txt"),
    ("Rug pull", "rug_pull", "rugpull_dataset.txt", "benign_rugpull_stratified.txt"),
    ("Ponzi", "ponzi", "ponzi.txt", "benign_ponzi_stratified.txt"),
    ("Honeypots", "honeypots_matched", "malicious_honeypots.txt", "benign_honeypots_sizematched.txt"),
]


def get_sizes(path):
    sizes = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = line[2:] if line.startswith("0x") else line
            sizes.append(len(raw) // 2)
    sizes.sort()
    return sizes


def quantile(sorted_vals, q):
    if not sorted_vals:
        return 0
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def summarize(sizes):
    n = len(sizes)
    if n == 0:
        return None
    return {
        "n": n,
        "mean": statistics.mean(sizes),
        "median": statistics.median(sizes),
        "std": statistics.stdev(sizes) if n > 1 else 0,
        "q25": quantile(sizes, 0.25),
        "q75": quantile(sizes, 0.75),
        "min": sizes[0],
        "max": sizes[-1],
        "bins": [
            sum(1 for s in sizes if s < 1000),
            sum(1 for s in sizes if 1000 <= s < 5000),
            sum(1 for s in sizes if 5000 <= s < 10000),
            sum(1 for s in sizes if 10000 <= s < 20000),
            sum(1 for s in sizes if s >= 20000),
        ],
    }


def collect():
    rows = []
    for task, folder, mal_f, ben_f in TASKS:
        mal = summarize(get_sizes(DATA / folder / mal_f))
        ben = summarize(get_sizes(DATA / folder / ben_f))
        rows.append((task, mal, ben))
    return rows


def print_text(rows):
    header = (f"{'Task':<14} {'Class':<5} {'n':>5}  "
              f"{'Mean':>6} {'Med':>6} {'Std':>6}  "
              f"{'Min':>5} {'Q25':>6} {'Q75':>6} {'Max':>6}  "
              f"{'<1K':>4} {'1-5K':>4} {'5-10K':>5} {'10-20K':>6} {'>20K':>4}")
    print(header)
    print("-" * len(header))
    for task, mal, ben in rows:
        for label, s in (("Mal", mal), ("Ben", ben)):
            if s is None:
                continue
            pcts = [f"{100*b/s['n']:.0f}%" for b in s["bins"]]
            print(f"{task:<14} {label:<5} {s['n']:>5}  "
                  f"{s['mean']:>6.0f} {s['median']:>6.0f} {s['std']:>6.0f}  "
                  f"{s['min']:>5} {s['q25']:>6.0f} {s['q75']:>6.0f} {s['max']:>6}  "
                  f"{pcts[0]:>4} {pcts[1]:>4} {pcts[2]:>5} {pcts[3]:>6} {pcts[4]:>4}")
    print()
    print("Sizes in bytes. EIP-170 limit = 24,576 bytes.")
    print()
    print(f"{'Task':<14} {'Median (Mal)':>13} {'Median (Ben)':>13} {'Ben - Mal':>11}")
    print("-" * 54)
    for task, mal, ben in rows:
        if mal is None or ben is None:
            continue
        delta = ben["median"] - mal["median"]
        print(f"{task:<14} {mal['median']:>11.0f} B {ben['median']:>11.0f} B "
              f"{delta:>+9.0f} B")


def print_latex(rows):
    print(r"\begin{tabular}{ll rrr rrr rrrrr}")
    print(r"\toprule")
    print(r" & & \multicolumn{3}{c}{\textbf{Summary (B)}} & "
          r"\multicolumn{3}{c}{\textbf{Quartiles (B)}} & "
          r"\multicolumn{5}{c}{\textbf{Distribution (\%)}} \\")
    print(r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-13}")
    print(r"\textbf{Task} & \textbf{Class} & "
          r"$n$ & Mean & Median & "
          r"Min & Q25 & Q75 & "
          r"$<$1K & 1--5K & 5--10K & 10--20K & $>$20K \\")
    print(r"\midrule")
    for task, mal, ben in rows:
        for i, (label, s) in enumerate((("Malicious", mal), ("Benign", ben))):
            if s is None:
                continue
            pcts = [f"{100*b/s['n']:.0f}" for b in s["bins"]]
            task_cell = task if i == 0 else ""
            print(f"{task_cell} & {label} & "
                  f"{s['n']} & {s['mean']:.0f} & {s['median']:.0f} & "
                  f"{s['min']} & {s['q25']:.0f} & {s['q75']:.0f} & "
                  f"{pcts[0]} & {pcts[1]} & {pcts[2]} & {pcts[3]} & {pcts[4]} \\\\")
        print(r"\addlinespace")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latex", action="store_true", help="emit a LaTeX tabular body")
    args = p.parse_args()
    rows = collect()
    if args.latex:
        print_latex(rows)
    else:
        print_text(rows)


if __name__ == "__main__":
    main()
