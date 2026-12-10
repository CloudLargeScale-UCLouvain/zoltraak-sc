"""
Feature extraction: bytecode -> opcode n-gram text for TF-IDF.

Reproduces Forta's suspicious contract detection approach:
disassemble bytecode to opcode names (dropping operands),
then join as space-separated text for TF-IDF vectorization.

Forta uses unigrams through 4-grams:
  - Unigram: "PUSH1"
  - Bigram:  "PUSH1 MSTORE"
  - 4-gram:  "PUSH1 MSTORE PUSH1 CALLDATASIZE"
"""

from typing import List

from evm.disassembler import disassemble


def bytecode_to_opcode_text(bytecode_hex: str) -> str:
    """
    Convert bytecode to a space-separated opcode name string.

    Disassembles bytecode, extracts only opcode names (no operands),
    and joins them with spaces. This text is then fed to TF-IDF.

    Args:
        bytecode_hex: Hex bytecode string (with or without 0x prefix).

    Returns:
        Space-separated string of opcode names, e.g. "PUSH1 MSTORE PUSH1 CALLDATASIZE".
    """
    instructions = disassemble(bytecode_hex)
    return " ".join(inst.name for inst in instructions)


def bytecodes_to_opcode_texts(bytecodes: List[str]) -> List[str]:
    """Convert a list of bytecodes to opcode text representations."""
    return [bytecode_to_opcode_text(bc) for bc in bytecodes]
