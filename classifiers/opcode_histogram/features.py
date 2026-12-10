"""
Feature extraction: bytecode -> 256-bin opcode histogram.

Each EVM opcode maps to a byte value (0x00-0xFF). We count occurrences
of each opcode in the bytecode to create a 256-dimensional feature vector.
PUSH operand bytes are skipped (they are data, not opcodes).
"""

import numpy as np

from evm.disassembler import disassemble, normalize_hex
from evm.opcodes import opcode_name


# Fixed list of all 256 possible byte values as "opcode" bins
OPCODE_BINS = list(range(256))
OPCODE_NAMES = [opcode_name(b) for b in OPCODE_BINS]


def bytecode_to_histogram(bytecode_hex: str) -> np.ndarray:
    """
    Convert bytecode to a 256-bin opcode frequency histogram.

    Disassembles the bytecode to correctly skip PUSH operand bytes,
    then counts each opcode byte value.

    Args:
        bytecode_hex: Hex bytecode string (with or without 0x prefix).

    Returns:
        np.ndarray of shape (256,) with opcode counts.
    """
    instructions = disassemble(bytecode_hex)
    hist = np.zeros(256, dtype=np.float64)
    for inst in instructions:
        hist[inst.opcode] += 1
    return hist


def bytecodes_to_features(bytecodes: list) -> np.ndarray:
    """
    Convert a list of bytecodes to a feature matrix.

    Args:
        bytecodes: List of hex bytecode strings.

    Returns:
        np.ndarray of shape (n_samples, 256).
    """
    features = np.zeros((len(bytecodes), 256), dtype=np.float64)
    for i, bc in enumerate(bytecodes):
        features[i] = bytecode_to_histogram(bc)
    return features
