"""
EVM bytecode disassembler and assembler.

Converts between hex bytecode strings and structured instruction lists.
"""

from dataclasses import dataclass
from typing import List, Optional

from evm.opcodes import OPCODES, get_push_size, opcode_name, _PUSH_SIZE_TABLE


@dataclass(slots=True)
class Instruction:
    """A single EVM instruction with its position and optional operand.

    ``slots=True``: the hot path allocates millions of these (one per instruction
    per disassemble/recompute/transform pass). Slots make construction faster and
    drop the per-instance ``__dict__``, roughly halving each object's memory. No
    code relies on ``__dict__``/``vars()``/dynamic attributes, so this is
    behaviour-preserving.

    NOT ``frozen=True`` — deliberately. recompute_offsets' object-reuse (C3) needs
    Instruction fields to never be mutated in place, but frozen enforces that by
    routing every field through ``object.__setattr__`` in ``__init__``, which
    measured ~1.75× slower on the allocation-heavy disasm/recompute path (2.89 s vs
    1.65 s for the primitive micro-bench) — a real slice of the GA win given the
    millions of allocations per run. The invariant is instead enforced statically,
    at zero runtime cost, by ``transforms/tests/test_no_instruction_mutation.py``,
    which fails if any assignment to ``.offset``/``.opcode``/``.operand`` on a
    non-``self`` target appears in evm/, transforms/, or agents/.
    """
    offset: int            # byte offset in the bytecode
    opcode: int            # opcode byte value (0x00-0xFF)
    operand: str = ""      # hex string of operand bytes (empty for non-PUSH)

    @property
    def name(self) -> str:
        return opcode_name(self.opcode)

    @property
    def size(self) -> int:
        """Total instruction size in bytes (opcode + operand)."""
        return 1 + len(self.operand) // 2

    def to_hex(self) -> str:
        """Convert back to hex string."""
        return f"{self.opcode:02x}{self.operand}"

    def __repr__(self) -> str:
        if self.operand:
            return f"{self.offset:04x}: {self.name} 0x{self.operand}"
        return f"{self.offset:04x}: {self.name}"


def hex_to_bytes(hex_str: str) -> List[int]:
    """
    Convert a hex string to a list of byte values.

    Handles optional '0x' prefix and whitespace.
    """
    s = hex_str.strip()
    if s.startswith("0x") or s.startswith("0X"):
        s = s[2:]
    s = s.replace(" ", "").replace("\n", "")
    if len(s) % 2 != 0:
        raise ValueError(f"Odd-length hex string: {len(s)} chars")
    # C-level parse (S3): identical List[int] to the per-byte int() comprehension,
    # but ~10x faster. Used by BYTE_MIMICRY and the CNN classifier on the hot path.
    return list(bytes.fromhex(s))


def normalize_hex(hex_str: str) -> str:
    """Strip 0x prefix and whitespace, lowercase."""
    s = hex_str.strip()
    if s.startswith("0x") or s.startswith("0X"):
        s = s[2:]
    return s.replace(" ", "").replace("\n", "").lower()


def disassemble(bytecode_hex: str) -> List[Instruction]:
    """
    Disassemble a hex bytecode string into a list of Instructions.

    Correctly handles PUSH1-PUSH32 operand bytes.
    Unknown opcodes are included with their byte value.

    Implementation note: uses ``bytes.fromhex`` (odd-length or non-hex input
    raises ``ValueError``) and derives each PUSH operand by slicing that
    ``bytes`` object and calling ``.hex()``, without building an intermediate
    Python int list.  A
    trailing PUSH whose operand runs off the end of the buffer truncates exactly
    as before (a short slice), and its offset is the same byte index ``i``.
    """
    raw = normalize_hex(bytecode_hex)
    if not raw:
        return []
    data = bytes.fromhex(raw)
    instructions = []
    append = instructions.append
    push_size = _PUSH_SIZE_TABLE
    i = 0
    n = len(data)

    while i < n:
        opbyte = data[i]
        push_n = push_size[opbyte]

        if push_n:
            # PUSH instruction: operand is the next push_n bytes as lowercase hex
            # (a short slice at end-of-buffer truncates, matching prior behaviour).
            append(Instruction(i, opbyte, data[i + 1:i + 1 + push_n].hex()))
            i += 1 + push_n
        else:
            append(Instruction(i, opbyte))
            i += 1

    return instructions


def assemble(instructions: List[Instruction]) -> str:
    """
    Assemble a list of Instructions back into a hex bytecode string.

    Returns lowercase hex without '0x' prefix.
    """
    parts = []
    for inst in instructions:
        parts.append(inst.to_hex())
    return "".join(parts)


def recompute_offsets(instructions: List[Instruction]) -> List[Instruction]:
    """Recompute instruction offsets after modifications.

    Reuses an instruction object unchanged when its offset is already correct
    (Instruction fields are never mutated in place anywhere in the codebase, so
    sharing a reference is safe and identical to allocating a fresh copy).  In
    the common fixup pass where no PUSH width changed, every offset already
    matches and this allocates nothing.  ``size`` is inlined as
    ``1 + len(operand)//2`` to avoid the per-instruction property call.
    """
    offset = 0
    result = []
    append = result.append
    for inst in instructions:
        if inst.offset == offset:
            append(inst)
        else:
            append(Instruction(offset, inst.opcode, inst.operand))
        offset += 1 + (len(inst.operand) >> 1)
    return result
