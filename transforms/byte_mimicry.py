"""
Byte mimicry transform: shift raw byte distribution toward benign mean.

Like OPCODE_MIMICRY but operates on the raw byte histogram (what the
CNN actually sees) instead of the opcode histogram. Computes which byte
values (0x00-0xFF) are under-represented vs the benign mean,
then injects those bytes directly in a dead-code block.

Since the payload is inside a dead-code wrapper (PUSH2 JUMP ... JUMPDEST),
it is never executed and can contain arbitrary byte values — no need for
valid instruction structure. This makes injection 3x more efficient than
OPCODE_MIMICRY (1 byte per deficit value vs 3 bytes for PUSH1 XX POP).

The benign profile (models/benign_byte_mean.npy) is the mean byte histogram of
datasets/benign_profile/, contracts that are in no train or test set
(scripts/compute_benign_profile.py).
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from evm.disassembler import normalize_hex, hex_to_bytes
from evm.insertion import insert_dead_code_blocks
from core.config import PROJECT_ROOT
from transforms.base import BaseTransform, register


# Cache
_BENIGN_BYTE_MEAN: Optional[np.ndarray] = None


def _load_benign_byte_profile() -> np.ndarray:
    global _BENIGN_BYTE_MEAN
    if _BENIGN_BYTE_MEAN is not None:
        return _BENIGN_BYTE_MEAN
    mean_path = PROJECT_ROOT / "models" / "benign_byte_mean.npy"
    if not mean_path.exists():
        raise FileNotFoundError(
            f"Benign byte profile not found at {mean_path}. "
            f"Run: python scripts/compute_benign_profile.py"
        )
    _BENIGN_BYTE_MEAN = np.load(mean_path)
    return _BENIGN_BYTE_MEAN


def _get_sample_byte_histogram(bytecode: str) -> np.ndarray:
    """Compute 256-bin histogram of raw byte values."""
    byte_vals = hex_to_bytes(bytecode)
    hist = np.zeros(256, dtype=np.float64)
    for b in byte_vals:
        hist[b] += 1
    return hist


@register
class ByteMimicryTransform(BaseTransform):
    """
    Shift raw byte distribution toward benign mean (~800B, budget-adaptive).

    Computes which byte values are under-represented in a malicious sample
    relative to the benign test-set mean, then injects those byte values
    directly into a dead-code block at a safe position.

    Payload bytes are emitted raw (1 byte each) in round-robin order
    across the top deficit byte values. Since the payload is inside a
    PUSH2+JUMP wrapper, it is never executed — any byte sequence is safe.

    This directly targets CNN classifiers which operate on raw byte values,
    unlike OPCODE_MIMICRY which targets the opcode histogram.
    """

    name = "BYTE_MIMICRY"
    description = "Inject raw bytes to shift byte distribution toward benign mean"
    estimated_cost = 800

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)

        if record is not None:
            return self._replay(bytecode, record)

        return self._fresh(bytecode, budget)

    def _fresh(self, bytecode: str, budget: Optional[int]) -> Tuple[str, dict]:
        benign_mean = _load_benign_byte_profile()
        sample_hist = _get_sample_byte_histogram(bytecode)

        # Compute deficit: which byte values are under-represented
        deficit = benign_mean - sample_hist

        # Collect byte values with positive deficit, capped at 50 copies each
        targets = {}  # byte_value -> copies_needed
        for byte_val in range(256):
            d = deficit[byte_val]
            if d > 0:
                targets[byte_val] = min(int(np.ceil(d)), 50)

        if not targets:
            return bytecode, {"no_targets": True}

        # Budget management
        if budget is not None:
            max_bytes = min(budget - 50, 1500)
        else:
            max_bytes = 1500

        if max_bytes <= 0:
            return bytecode, {"no_targets": True}

        # Round-robin: inject one copy of each deficit byte per round,
        # cycling until budget is exhausted. This ensures all deficit
        # byte values get coverage rather than spending everything on
        # whichever byte has the largest raw deficit.
        payload_bytes: List[int] = []
        total_bytes = 0
        remaining = dict(targets)

        while remaining and total_bytes < max_bytes:
            made_progress = False
            for byte_val in list(remaining):
                if total_bytes >= max_bytes:
                    break
                payload_bytes.append(byte_val)
                total_bytes += 1
                remaining[byte_val] -= 1
                if remaining[byte_val] <= 0:
                    del remaining[byte_val]
                made_progress = True
            if not made_progress:
                break

        if not payload_bytes:
            return bytecode, {"no_targets": True}

        # Build payload hex: raw bytes directly (no instruction wrapping needed)
        payload_hex = "".join(f"{b:02x}" for b in payload_bytes)

        # Insert as a single wrapped dead-code block at a safe position
        result, ins_rec = insert_dead_code_blocks(bytecode, [payload_hex])

        out_record = {
            "payload_hex": payload_hex,
            "n_deficit_bytes": len(targets),
            "n_injected": len(payload_bytes),
            "ins": ins_rec,
        }
        return result, out_record

    def _replay(self, bytecode: str, record: dict) -> Tuple[str, dict]:
        if record.get("no_targets"):
            return bytecode, record

        payload_hex = record["payload_hex"]
        ins_rec = record.get("ins")
        result, new_ins_rec = insert_dead_code_blocks(bytecode, [payload_hex], ins_rec)
        return result, {**record, "ins": new_ins_rec}
