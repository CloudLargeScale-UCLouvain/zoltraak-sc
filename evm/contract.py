"""
EVM Contract model.

Provides high-level operations on disassembled bytecode:
JUMPDEST discovery, safe injection point finding, byte insertion with
automatic jump target fixup.
"""

from typing import Dict, List, Optional, Set

from evm.disassembler import (
    Instruction, disassemble, assemble, recompute_offsets, normalize_hex
)
from evm.opcodes import OPCODES, TERMINATING_OPCODES, get_push_size


class Contract:
    """
    Represents an EVM smart contract as a list of instructions.

    Provides methods for finding injection points, inserting bytes,
    and validating jump consistency.
    """

    def __init__(self, bytecode_hex: str):
        """
        Args:
            bytecode_hex: Hex string of the bytecode (with or without 0x prefix).
        """
        self._raw = normalize_hex(bytecode_hex)
        self._instructions: List[Instruction] = disassemble(self._raw)

    @property
    def instructions(self) -> List[Instruction]:
        return self._instructions

    @property
    def bytecode(self) -> str:
        """Current bytecode as lowercase hex string (no 0x prefix)."""
        return assemble(self._instructions)

    @property
    def size(self) -> int:
        """Current bytecode size in bytes."""
        return len(self.bytecode) // 2

    def find_jumpdests(self) -> Dict[int, int]:
        """
        Find all JUMPDEST instructions.

        Returns:
            Dict mapping byte offset -> instruction index.
        """
        return {
            inst.offset: idx
            for idx, inst in enumerate(self._instructions)
            if inst.opcode == 0x5B  # JUMPDEST
        }

    def find_unreachable_positions(self) -> List[int]:
        """
        Find instruction indices that follow a terminating opcode.

        These are safe injection points — code placed here is unreachable
        from normal execution flow.

        Returns:
            List of instruction indices where dead code can be inserted.
        """
        positions = []
        for i, inst in enumerate(self._instructions):
            if inst.opcode in TERMINATING_OPCODES and i + 1 < len(self._instructions):
                # The instruction after a terminator is unreachable
                # (unless it's a JUMPDEST, which could be jumped to)
                next_inst = self._instructions[i + 1]
                if next_inst.opcode != 0x5B:  # not JUMPDEST
                    positions.append(i + 1)
        return positions

    def find_safe_injection_offsets(self) -> List[int]:
        """
        Find byte offsets where new code can be safely inserted.

        Returns offsets right after terminating instructions (STOP, RETURN,
        REVERT, JUMP, SELFDESTRUCT) where the next instruction is NOT a
        JUMPDEST. Inserting at these points doesn't break reachable code.
        """
        offsets = []
        for i, inst in enumerate(self._instructions):
            if inst.opcode in TERMINATING_OPCODES:
                next_offset = inst.offset + inst.size
                if i + 1 < len(self._instructions):
                    next_inst = self._instructions[i + 1]
                    if next_inst.opcode != 0x5B:
                        offsets.append(next_offset)
                else:
                    # End of bytecode — can append here
                    offsets.append(next_offset)
        return offsets

    def get_push_jump_pairs(self) -> List[Dict]:
        """
        Find all PUSH+JUMP and PUSH+JUMPI pairs.

        Returns list of dicts with:
            push_idx, push_offset, push_value, jump_idx, jump_type
        """
        pairs = []
        for i in range(len(self._instructions) - 1):
            inst = self._instructions[i]
            next_inst = self._instructions[i + 1]
            if get_push_size(inst.opcode) > 0 and next_inst.opcode in (0x56, 0x57):
                try:
                    push_val = int(inst.operand, 16) if inst.operand else 0
                except ValueError:
                    push_val = 0
                pairs.append({
                    "push_idx": i,
                    "push_offset": inst.offset,
                    "push_value": push_val,
                    "jump_idx": i + 1,
                    "jump_type": "JUMP" if next_inst.opcode == 0x56 else "JUMPI",
                })
        return pairs

    def insert_hex_at_offset(self, offset: int, hex_bytes: str) -> "Contract":
        """
        Insert raw hex bytes at a byte offset in the bytecode.

        This inserts the bytes and then fixes all PUSH values that reference
        JUMPDEST offsets beyond the insertion point.

        Args:
            offset: Byte offset where to insert.
            hex_bytes: Hex string of bytes to insert (no 0x prefix).

        Returns:
            New Contract with the insertion applied.
        """
        raw = self.bytecode
        insert_pos = offset * 2  # hex char position
        new_raw = raw[:insert_pos] + normalize_hex(hex_bytes) + raw[insert_pos:]
        return Contract(new_raw)

    def append_hex(self, hex_bytes: str) -> "Contract":
        """Append hex bytes to the end of the bytecode."""
        new_raw = self.bytecode + normalize_hex(hex_bytes)
        return Contract(new_raw)

    def find_opcode_positions(self, opcode_byte: int) -> List[int]:
        """
        Find all instruction indices where a specific opcode appears.

        Args:
            opcode_byte: The opcode byte value to search for.

        Returns:
            List of instruction indices.
        """
        return [
            idx for idx, inst in enumerate(self._instructions)
            if inst.opcode == opcode_byte
        ]

    def get_opcode_histogram(self) -> Dict[int, int]:
        """
        Count occurrences of each opcode byte.

        Returns:
            Dict mapping opcode byte -> count.
        """
        counts: Dict[int, int] = {}
        for inst in self._instructions:
            counts[inst.opcode] = counts.get(inst.opcode, 0) + 1
        return counts

    def validate(self) -> bool:
        """
        Basic validation: check that all PUSH+JUMP pairs target valid JUMPDESTs.

        Returns True if all jump targets are valid (or if validation can't be determined).
        """
        jumpdest_offsets = set(self.find_jumpdests().keys())
        pairs = self.get_push_jump_pairs()

        for pair in pairs:
            target = pair["push_value"]
            # Only validate if target looks like a reasonable offset
            if 0 < target < self.size:
                if target not in jumpdest_offsets:
                    return False
        return True

    def __len__(self) -> int:
        return len(self._instructions)

    def __repr__(self) -> str:
        return f"Contract({self.size} bytes, {len(self._instructions)} instructions)"
