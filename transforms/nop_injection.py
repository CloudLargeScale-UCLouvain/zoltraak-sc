"""
PUSH_POP_PADDING transform: inject 5 sleds of 20 unreachable PUSH+POP pairs (~325 B).

Dead-code payloads are wrapped in JUMP-over blocks and inserted at safe
positions (after terminating opcodes). All existing jump targets are
automatically fixed via ``evm.insertion``.
"""

import random
from typing import Optional, Tuple

from evm.disassembler import normalize_hex
from evm.insertion import insert_dead_code_blocks
from transforms.base import BaseTransform, register


def _build_nop_payload(num_pairs: int, record: Optional[dict] = None) -> Tuple[str, dict]:
    """Build a single NOP sled payload: PUSH1 <random> POP repeated."""
    if record is not None:
        values = record["values"]
    else:
        # Seeded RNG (not secrets) so runs are reproducible from the attack seed.
        # Dead-code filler bytes: no semantic effect, only reproducibility.
        values = [random.randbytes(1).hex() for _ in range(num_pairs)]
    payload = "".join(f"60{v}50" for v in values)
    return payload, {"values": values}


@register
class PushPopPaddingTransform(BaseTransform):
    """Insert 5 NOP sleds of 20 PUSH+POP pairs each (~325 bytes)."""

    name = "PUSH_POP_PADDING"
    description = "5 sleds x 20 diverse PUSH+POP pairs in unreachable code"
    estimated_cost = 325

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        num_sleds = 5
        pairs_per_sled = 20

        sled_records = (record.get("sleds") or [None] * num_sleds) if record else [None] * num_sleds

        payloads, out_sled_recs = [], []
        for i in range(num_sleds):
            sr = sled_records[i] if i < len(sled_records) else None
            payload, rec = _build_nop_payload(pairs_per_sled, sr)
            payloads.append(payload)
            out_sled_recs.append(rec)

        ins_record = record.get("ins") if record else None
        result, ins_rec = insert_dead_code_blocks(bytecode, payloads, ins_record)

        return result, {"sleds": out_sled_recs, "ins": ins_rec}
