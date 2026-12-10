"""
EVM bytecode validation utilities.

Checks bytecode validity, deployability (24KB EIP-170 limit),
and collects bytecode statistics.
"""

import re
from typing import Dict, Tuple

from evm.disassembler import normalize_hex, disassemble
from evm.opcodes import opcode_name


# EIP-170: Maximum contract code size
EVM_MAX_SIZE = 24576  # bytes


def is_valid_hex(hex_str: str) -> bool:
    """Check if a string is valid hex bytecode."""
    try:
        s = normalize_hex(hex_str)
        if not s:
            return False
        if len(s) % 2 != 0:
            return False
        return bool(re.fullmatch(r'[0-9a-f]+', s))
    except Exception:
        return False


def is_deployable(bytecode_hex: str) -> Tuple[bool, str]:
    """
    Check if bytecode is deployable on the EVM.

    Returns:
        (is_deployable, reason_if_not)
    """
    if not is_valid_hex(bytecode_hex):
        return False, "Invalid hex"

    s = normalize_hex(bytecode_hex)
    size = len(s) // 2

    if size == 0:
        return False, "Empty bytecode"
    if size > EVM_MAX_SIZE:
        return False, f"Exceeds EIP-170 limit: {size} > {EVM_MAX_SIZE} bytes"

    return True, ""


def get_stats(bytecode_hex: str) -> Dict:
    """
    Compute bytecode statistics.

    Returns dict with:
        size, opcode_counts, n_instructions, has_selfdestruct,
        has_delegatecall, has_create, has_create2
    """
    s = normalize_hex(bytecode_hex)
    instructions = disassemble(s)

    opcode_counts: Dict[str, int] = {}
    for inst in instructions:
        name = opcode_name(inst.opcode)
        opcode_counts[name] = opcode_counts.get(name, 0) + 1

    return {
        "size": len(s) // 2,
        "n_instructions": len(instructions),
        "opcode_counts": opcode_counts,
        "has_selfdestruct": opcode_counts.get("SELFDESTRUCT", 0) > 0,
        "has_delegatecall": opcode_counts.get("DELEGATECALL", 0) > 0,
        "has_create": opcode_counts.get("CREATE", 0) > 0,
        "has_create2": opcode_counts.get("CREATE2", 0) > 0,
        "remaining_budget": max(0, EVM_MAX_SIZE - len(s) // 2),
    }
