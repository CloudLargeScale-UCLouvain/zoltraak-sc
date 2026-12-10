"""ASR per optimizer of one LookAhead attack directory (written by la_attack.py).

usage: python lookahead/aggregate.py <out_dir>
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for agent in ["random", "mab", "ga"]:
    runs = sorted((root / agent).glob("0x*/results.json"))
    ev = sum(json.load(open(p))[0]["evasive"] for p in runs)
    print(f"{agent:7s} {ev:3d}/{len(runs):3d}  ASR {100 * ev / max(1, len(runs)):.1f}%")
