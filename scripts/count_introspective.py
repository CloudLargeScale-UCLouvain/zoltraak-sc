"""tab:introspective: attack-set contracts that use CODESIZE, CODECOPY or PC (linear disassembly).

Reads models/<dataset>/test_common_correct_malicious.txt (the attack set of each task).
Run from the repository root:  python scripts/count_introspective.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evm.disassembler import disassemble, normalize_hex  # noqa: E402

DATASETS = ["phishing1_PhishingHook", "phishing2_sizematched", "rug_pull", "ponzi", "honeypots_matched"]
OPS = ["CODESIZE", "CODECOPY", "PC"]

for ds in DATASETS:
    lines = [l.strip() for l in open(f"models/{ds}/test_common_correct_malicious.txt") if l.strip()]
    count = dict.fromkeys(OPS, 0)
    for bc in lines:
        names = {getattr(i, "name", None) or i.opcode_name for i in disassemble(normalize_hex(bc))}
        for op in OPS:
            count[op] += op in names
    n = len(lines)
    print(f"{ds:24s} & {n} & " + " & ".join(f"{count[op]} ({100 * count[op] / n:.0f}\\%)" for op in OPS) + r" \\")
