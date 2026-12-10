"""Compute the benign profiles used by OPCODE_MIMICRY and BYTE_MIMICRY.

Reads datasets/benign_profile/benign_profile_dataset.txt (benign contracts that are
in no train or test set) and writes to models/:
  benign_mean.npy, benign_std.npy            mean / std of the opcode histogram
  benign_byte_mean.npy, benign_byte_std.npy  mean / std of the raw byte histogram

Usage (from the repository root):  python scripts/compute_benign_profile.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifiers.opcode_histogram.features import bytecode_to_histogram  # noqa: E402
from core.config import PROJECT_ROOT  # noqa: E402
from evm.disassembler import hex_to_bytes, normalize_hex  # noqa: E402

src = PROJECT_ROOT / "datasets" / "benign_profile" / "benign_profile_dataset.txt"
bytecodes = [line.strip() for line in open(src) if line.strip()]

opcode_hist = np.array([bytecode_to_histogram(bc) for bc in bytecodes])
byte_hist = np.array([np.bincount(np.array(hex_to_bytes(normalize_hex(bc)), dtype=np.uint8),
                                  minlength=256) for bc in bytecodes])

out = PROJECT_ROOT / "models"
np.save(out / "benign_mean.npy", opcode_hist.mean(axis=0))
np.save(out / "benign_std.npy", opcode_hist.std(axis=0))
np.save(out / "benign_byte_mean.npy", byte_hist.mean(axis=0))
np.save(out / "benign_byte_std.npy", byte_hist.std(axis=0))
print(f"{len(bytecodes)} contracts -> {out}/benign_{{mean,std,byte_mean,byte_std}}.npy")
