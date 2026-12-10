"""
EVM opcode definitions.

Clean dataclass-based design. Each opcode has: name, byte value, gas cost,
stack inputs, stack outputs, and optional metadata.
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Opcode:
    """Single EVM opcode definition."""
    name: str
    byte: int          # 0x00 - 0xFF
    gas: int           # base gas cost
    stack_in: int      # number of stack items consumed
    stack_out: int     # number of stack items produced
    size: int = 1      # instruction size in bytes (1 for most, 2-33 for PUSHn)
    terminates: bool = False  # True for STOP, RETURN, REVERT, INVALID, SELFDESTRUCT

    @property
    def hex(self) -> str:
        """Byte as 2-char hex string."""
        return f"{self.byte:02x}"

    def __repr__(self) -> str:
        return f"Opcode({self.name}, 0x{self.byte:02x})"


def _build_opcodes() -> Dict[int, Opcode]:
    """Build the complete EVM opcode table (Shanghai+)."""
    ops = {}

    def add(name, byte, gas, si, so, **kw):
        ops[byte] = Opcode(name=name, byte=byte, gas=gas, stack_in=si, stack_out=so, **kw)

    # 0x00: Stop and Arithmetic
    add("STOP",       0x00, 0,  0, 0, terminates=True)
    add("ADD",        0x01, 3,  2, 1)
    add("MUL",        0x02, 5,  2, 1)
    add("SUB",        0x03, 3,  2, 1)
    add("DIV",        0x04, 5,  2, 1)
    add("SDIV",       0x05, 5,  2, 1)
    add("MOD",        0x06, 5,  2, 1)
    add("SMOD",       0x07, 5,  2, 1)
    add("ADDMOD",     0x08, 8,  3, 1)
    add("MULMOD",     0x09, 8,  3, 1)
    add("EXP",        0x0A, 10, 2, 1)
    add("SIGNEXTEND", 0x0B, 5,  2, 1)

    # 0x10: Comparison & Bitwise Logic
    add("LT",     0x10, 3, 2, 1)
    add("GT",     0x11, 3, 2, 1)
    add("SLT",    0x12, 3, 2, 1)
    add("SGT",    0x13, 3, 2, 1)
    add("EQ",     0x14, 3, 2, 1)
    add("ISZERO", 0x15, 3, 1, 1)
    add("AND",    0x16, 3, 2, 1)
    add("OR",     0x17, 3, 2, 1)
    add("XOR",    0x18, 3, 2, 1)
    add("NOT",    0x19, 3, 1, 1)
    add("BYTE",   0x1A, 3, 2, 1)
    add("SHL",    0x1B, 3, 2, 1)
    add("SHR",    0x1C, 3, 2, 1)
    add("SAR",    0x1D, 3, 2, 1)

    # 0x20: Keccak256
    add("KECCAK256", 0x20, 30, 2, 1)

    # 0x30: Environmental Information
    add("ADDRESS",        0x30, 2,  0, 1)
    add("BALANCE",        0x31, 100, 1, 1)
    add("ORIGIN",         0x32, 2,  0, 1)
    add("CALLER",         0x33, 2,  0, 1)
    add("CALLVALUE",      0x34, 2,  0, 1)
    add("CALLDATALOAD",   0x35, 3,  1, 1)
    add("CALLDATASIZE",   0x36, 2,  0, 1)
    add("CALLDATACOPY",   0x37, 3,  3, 0)
    add("CODESIZE",       0x38, 2,  0, 1)
    add("CODECOPY",       0x39, 3,  3, 0)
    add("GASPRICE",       0x3A, 2,  0, 1)
    add("EXTCODESIZE",    0x3B, 100, 1, 1)
    add("EXTCODECOPY",    0x3C, 100, 4, 0)
    add("RETURNDATASIZE", 0x3D, 2,  0, 1)
    add("RETURNDATACOPY", 0x3E, 3,  3, 0)
    add("EXTCODEHASH",    0x3F, 100, 1, 1)

    # 0x40: Block Information
    add("BLOCKHASH",   0x40, 20, 1, 1)
    add("COINBASE",    0x41, 2,  0, 1)
    add("TIMESTAMP",   0x42, 2,  0, 1)
    add("NUMBER",      0x43, 2,  0, 1)
    add("PREVRANDAO",  0x44, 2,  0, 1)  # was DIFFICULTY pre-merge
    add("GASLIMIT",    0x45, 2,  0, 1)
    add("CHAINID",     0x46, 2,  0, 1)
    add("SELFBALANCE", 0x47, 5,  0, 1)
    add("BASEFEE",     0x48, 2,  0, 1)

    # 0x50: Stack, Memory, Storage, Flow
    add("POP",      0x50, 2,  1, 0)
    add("MLOAD",    0x51, 3,  1, 1)
    add("MSTORE",   0x52, 3,  2, 0)
    add("MSTORE8",  0x53, 3,  2, 0)
    add("SLOAD",    0x54, 100, 1, 1)
    add("SSTORE",   0x55, 100, 2, 0)
    add("JUMP",     0x56, 8,  1, 0)
    add("JUMPI",    0x57, 10, 2, 0)
    add("PC",       0x58, 2,  0, 1)
    add("MSIZE",    0x59, 2,  0, 1)
    add("GAS",      0x5A, 2,  0, 1)
    add("JUMPDEST", 0x5B, 1,  0, 0)

    # 0x5F: PUSH0 (Shanghai)
    add("PUSH0", 0x5F, 2, 0, 1)

    # 0x60-0x7F: PUSHn (1-32 bytes)
    for n in range(1, 33):
        add(f"PUSH{n}", 0x5F + n, 3, 0, 1, size=1 + n)

    # 0x80-0x8F: DUPn
    for n in range(1, 17):
        add(f"DUP{n}", 0x7F + n, 3, n, n + 1)

    # 0x90-0x9F: SWAPn
    for n in range(1, 17):
        add(f"SWAP{n}", 0x8F + n, 3, n + 1, n + 1)

    # 0xA0-0xA4: LOGn
    for n in range(5):
        add(f"LOG{n}", 0xA0 + n, 375, 2 + n, 0)

    # 0xF0: System operations
    add("CREATE",       0xF0, 32000, 3, 1)
    add("CALL",         0xF1, 100,   7, 1)
    add("CALLCODE",     0xF2, 100,   7, 1)
    add("RETURN",       0xF3, 0,     2, 0, terminates=True)
    add("DELEGATECALL", 0xF4, 100,   6, 1)
    add("CREATE2",      0xF5, 32000, 4, 1)
    add("STATICCALL",   0xFA, 100,   6, 1)
    add("REVERT",       0xFD, 0,     2, 0, terminates=True)
    add("INVALID",      0xFE, 0,     0, 0, terminates=True)
    add("SELFDESTRUCT", 0xFF, 5000,  1, 0, terminates=True)

    return ops


# Main lookup tables
OPCODES: Dict[int, Opcode] = _build_opcodes()
OPCODES_BY_NAME: Dict[str, Opcode] = {op.name: op for op in OPCODES.values()}

# Convenience sets
PUSH_RANGE = range(0x60, 0x80)   # PUSH1 through PUSH32
DUP_RANGE = range(0x80, 0x90)    # DUP1 through DUP16
SWAP_RANGE = range(0x90, 0xA0)   # SWAP1 through SWAP16
LOG_RANGE = range(0xA0, 0xA5)    # LOG0 through LOG4

TERMINATING_OPCODES = frozenset(
    op.byte for op in OPCODES.values() if op.terminates
)


# Precomputed operand-size lookup: index by opcode byte (0x00-0xFF) -> number of
# PUSH operand bytes (0 for every non-PUSH opcode, including PUSH0 at 0x5F).
# A tuple index replaces the branch chain below; get_push_size is called millions
# of times per attack (disassembly + every stack-simulation scan), so this is the
# single hottest lookup in the pipeline.
_PUSH_SIZE_TABLE = tuple(
    (b - 0x5F) if 0x60 <= b <= 0x7F else 0
    for b in range(256)
)


def get_push_size(byte_val: int) -> int:
    """Return number of operand bytes for a PUSH instruction (0 for non-PUSH).

    ``byte_val`` is always a real opcode byte (0x00-0xFF) in this codebase.
    PUSH0 (0x5F) and every non-PUSH
    opcode return 0; PUSH1..PUSH32 (0x60..0x7F) return 1..32.
    """
    return _PUSH_SIZE_TABLE[byte_val]


def opcode_name(byte_val: int) -> str:
    """Get opcode name from byte value, or 'UNKNOWN_XX' if undefined."""
    if byte_val in OPCODES:
        return OPCODES[byte_val].name
    return f"UNKNOWN_{byte_val:02x}"
