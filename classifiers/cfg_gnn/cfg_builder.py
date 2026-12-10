"""
Control Flow Graph builder for EVM bytecode.

Ported from ByteEye's CFG construction (cfg_Construct.py, basic_Block.py,
basic_CFG.py) and simplified for our use case:
  - Input: raw hex bytecode (0x-prefixed or not)
  - Output: list of BasicBlock objects + edge list

The algorithm:
  1. Disassemble bytecode into instructions (using evm.disassembler)
  2. Split into basic blocks at JUMPDEST boundaries and after terminators
     (STOP, RETURN, REVERT, INVALID, SELFDESTRUCT, JUMP, JUMPI)
  3. Resolve edges:
     a. Fall-through: block ending in a non-terminator flows to next block
     b. PUSH+JUMP: constant jump target resolved from preceding PUSH operand
     c. JUMPI: both jump target edge and fall-through edge
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from evm.disassembler import Instruction, disassemble


# Opcodes that terminate a basic block (no fall-through)
_BLOCK_TERMINATORS = frozenset({
    0x00,  # STOP
    0x56,  # JUMP
    0x57,  # JUMPI
    0xF3,  # RETURN
    0xFD,  # REVERT
    0xFE,  # INVALID
    0xFF,  # SELFDESTRUCT
})


@dataclass
class BasicBlock:
    """A basic block in the CFG.

    Attributes:
        index:        Block index (0-based, sequential).
        start_offset: Byte offset of the first instruction in this block.
        instructions: List of Instruction objects belonging to this block.
    """
    index: int
    start_offset: int
    instructions: List[Instruction] = field(default_factory=list)

    @property
    def last_opcode(self) -> int:
        """Opcode byte of the last instruction, or -1 if the block is empty."""
        if not self.instructions:
            return -1
        return self.instructions[-1].opcode


@dataclass
class CFG:
    """Control flow graph: basic blocks + directed edges.

    Attributes:
        blocks: List of BasicBlock objects, ordered by start_offset.
        edges:  List of (source_block_index, target_block_index) tuples.
    """
    blocks: List[BasicBlock]
    edges: List[Tuple[int, int]]


def build_cfg(bytecode_hex: str) -> CFG:
    """
    Build a control flow graph from raw hex bytecode.

    Args:
        bytecode_hex: Hex string (with or without 0x prefix).

    Returns:
        CFG with basic blocks and edge list.
    """
    instructions = disassemble(bytecode_hex)
    if not instructions:
        return CFG(blocks=[BasicBlock(index=0, start_offset=0)], edges=[])

    # --- Step 1: Identify block boundaries ---
    # A new block starts at:
    #   - offset 0 (the entry point)
    #   - any JUMPDEST instruction
    #   - the instruction immediately after a terminator
    block_starts = {0}
    for i, inst in enumerate(instructions):
        if inst.opcode == 0x5B:  # JUMPDEST
            block_starts.add(inst.offset)
        if inst.opcode in _BLOCK_TERMINATORS:
            if i + 1 < len(instructions):
                block_starts.add(instructions[i + 1].offset)

    sorted_starts = sorted(block_starts)
    offset_to_block = {off: idx for idx, off in enumerate(sorted_starts)}

    # --- Step 2: Assign instructions to blocks ---
    blocks = [BasicBlock(index=i, start_offset=off) for i, off in enumerate(sorted_starts)]
    block_idx = 0
    for inst in instructions:
        while block_idx + 1 < len(blocks) and inst.offset >= blocks[block_idx + 1].start_offset:
            block_idx += 1
        blocks[block_idx].instructions.append(inst)

    # --- Step 3: Build edges ---
    edges: List[Tuple[int, int]] = []

    for block in blocks:
        if not block.instructions:
            continue

        last = block.instructions[-1]
        next_block_idx = block.index + 1

        if last.opcode == 0x56:  # JUMP (unconditional)
            target = _resolve_push_jump_target(block.instructions)
            if target is not None and target in offset_to_block:
                edges.append((block.index, offset_to_block[target]))

        elif last.opcode == 0x57:  # JUMPI (conditional)
            # Fall-through edge (condition is false)
            if next_block_idx < len(blocks):
                edges.append((block.index, next_block_idx))
            # Jump target edge (condition is true)
            target = _resolve_push_jump_target(block.instructions)
            if target is not None and target in offset_to_block:
                edges.append((block.index, offset_to_block[target]))

        elif last.opcode in (0x00, 0xF3, 0xFD, 0xFE, 0xFF):
            pass  # Terminal opcodes — no outgoing edges

        else:
            # Non-terminator — falls through to the next block
            if next_block_idx < len(blocks):
                edges.append((block.index, next_block_idx))

    return CFG(blocks=blocks, edges=edges)


def _resolve_push_jump_target(instructions: List[Instruction]) -> Optional[int]:
    """
    Resolve jump target from a PUSH+JUMP or PUSH+JUMPI pattern.

    Looks at the instruction immediately before the JUMP/JUMPI.
    If it is a PUSHn, parses the operand as the jump target offset.

    Returns:
        Target byte offset, or None if the pattern doesn't match.
    """
    if len(instructions) < 2:
        return None

    push_inst = instructions[-2]

    # PUSH0 = 0x5F, PUSH1..PUSH32 = 0x60..0x7F
    if not (0x5F <= push_inst.opcode <= 0x7F):
        return None

    if push_inst.opcode == 0x5F:  # PUSH0 pushes 0
        return 0

    if not push_inst.operand:
        return None

    return int(push_inst.operand, 16)
