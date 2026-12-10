"""
Byte scatter transform: insert single-byte JUMPDEST opcodes at many positions.

Designed to maximally disrupt byte n-gram alignment for CNN-based classifiers.
Each insertion shifts all subsequent bytes by 1, breaking every learned
n-gram pattern after the insertion point. With 30+ insertion points distributed
throughout the contract, this breaks n-gram alignment at many locations.

Unlike FAKE_BRANCH (which inserts multi-byte sequences at fewer positions),
JUMPDEST_SCATTER inserts minimal-size payloads at maximum positions for
maximum byte-shift disruption per byte added.

Uses insert_single_opcodes to ensure insertion at instruction boundaries
with automatic jump target fixup.
"""

from typing import Optional, Tuple

from evm.disassembler import normalize_hex
from evm.insertion import insert_single_opcodes
from transforms.base import BaseTransform, register


NUM_INSERTIONS = 30  # Number of single-byte insertions


@register
class JumpdestScatterTransform(BaseTransform):
    """
    Insert JUMPDEST (0x5B) bytes at many distributed positions (~30B).

    Inserts 30 single JUMPDEST opcodes at instruction boundaries throughout
    the bytecode. Each insertion is only 1 byte but shifts all
    subsequent bytes, breaking byte n-gram alignment at that point.

    This is the most byte-shift-efficient transform: 30 bytes added creates
    30 n-gram break points. By contrast, FAKE_BRANCH adds ~120 bytes but only
    creates 18 break points (12 JUMPDESTs + 6 links).
    """

    name = "JUMPDEST_SCATTER"
    description = "Scatter single JUMPDEST bytes at many positions for n-gram disruption"
    estimated_cost = 30

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)

        ins_record = record.get("ins") if record else None
        result, ins_rec = insert_single_opcodes(
            bytecode,
            opcode_byte=0x5B,
            num=NUM_INSERTIONS,
            record=ins_record,
            focus_bytes=24576,
        )
        return result, {"ins": ins_rec}
