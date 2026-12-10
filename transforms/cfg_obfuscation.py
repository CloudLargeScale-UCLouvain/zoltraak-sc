"""
FAKE_BRANCH transform.

Inserts fake JUMPDESTs and links them with never-taken conditional jumps
to create fake control-flow edges that confuse structural analysis.
Configuration: 24 JUMPDESTs + 12 links (~96 B).

Step 1 uses insert_single_opcodes for JUMPDESTs (instruction-boundary safe).
Step 2 uses insert_instruction_sequences for JUMPI links (boundary-safe + fixup).
Link PUSH2 targets are post-fixed to point to real JUMPDEST offsets.
"""

import random
from typing import Optional, Tuple

from evm.disassembler import (
    Instruction, normalize_hex, disassemble, assemble, recompute_offsets,
)
from evm.insertion import (
    insert_single_opcodes, insert_instruction_sequences,
    _offset_to_index_map,
    replay_single_opcode_insertion, replay_sequence_insertion,
    compose_orig_idx, fixup_with_original,
)
from transforms.base import BaseTransform, register


def _fix_link_targets(bytecode_hex: str) -> str:
    """
    Post-fix JUMPI link targets: ensure PUSH1 00 PUSH2 <X> JUMPI sequences
    have X pointing to a real JUMPDEST.
    """
    insts = disassemble(bytecode_hex)

    # Collect all JUMPDEST offsets
    jd_offsets = [inst.offset for inst in insts if inst.opcode == 0x5B]
    if not jd_offsets:
        return bytecode_hex

    modified = False
    for i in range(len(insts) - 2):
        # Match PUSH1 00, PUSH2 <target>, JUMPI
        i0, i1, i2 = insts[i], insts[i + 1], insts[i + 2]
        if (i0.opcode == 0x60 and i0.operand == "00"
                and i1.opcode == 0x61 and i2.opcode == 0x57):
            try:
                target = int(i1.operand, 16)
            except (ValueError, TypeError):
                continue
            if target not in set(jd_offsets):
                # Pick the nearest JUMPDEST
                nearest = min(jd_offsets, key=lambda x: abs(x - target))
                insts[i + 1] = Instruction(
                    i1.offset, 0x61, f"{nearest:04x}",
                )
                modified = True

    if modified:
        return assemble(insts)
    return bytecode_hex


def _apply_cfg_spam(bytecode: str, num_jumpdests: int, num_links: int,
                    record: Optional[dict] = None) -> Tuple[str, dict]:
    """Core FAKE_BRANCH logic, shared across intensity variants.

    Two-pass insertion with a composed fixup at the end for soundness:
    each pass runs its own fixup (detecting targets from its immediate
    predecessor), then a final pass re-detects targets from the *truly
    original* code via composed orig_idx chains.  This guarantees that
    return-address PUSHes split by step-1 JUMPDESTs are still remapped.
    """
    bytecode = normalize_hex(bytecode)
    original_insts = disassemble(bytecode)

    # Step 1: Insert fake JUMPDESTs at instruction boundaries
    jd_record = record.get("jd") if record else None
    step1_result, jd_rec = insert_single_opcodes(
        bytecode, 0x5B, num_jumpdests, record=jd_record,
    )

    # Step 2: Insert never-taken JUMPI links at instruction boundaries
    # Pattern: PUSH1 00 PUSH2 <target> JUMPI  (condition=0, never jumps)
    if record is not None:
        link_targets = record.get("link_targets", [])
        link_rec = record.get("link")
    else:
        # Use placeholder targets (will be fixed in post-processing)
        link_targets = ["0000"] * num_links
        link_rec = None

    link_seqs = [f"600061{t}57" for t in link_targets]
    result, lk_rec = insert_instruction_sequences(
        step1_result, link_seqs, record=link_rec,
    )

    # Step 3: Post-fix link targets to point to real JUMPDESTs
    result = _fix_link_targets(result)

    # Step 4: Jump fixup — compose orig_idx chains from both passes and
    # re-run fixup using the truly original instructions.  This catches
    # return-address PUSHes that step 2's fixup missed because step-1
    # JUMPDESTs fragmented their basic blocks.
    step1_insts = disassemble(step1_result)
    orig_idx_1 = replay_single_opcode_insertion(
        len(original_insts),
        jd_rec["off"],
        _offset_to_index_map(original_insts),
    )
    orig_idx_2 = replay_sequence_insertion(
        len(step1_insts),
        lk_rec["idx"],
        lk_rec["seq"],
    )
    composed = compose_orig_idx(orig_idx_2, orig_idx_1)

    final_insts = disassemble(result)
    final_insts = fixup_with_original(original_insts, final_insts, composed)
    result = assemble(final_insts)

    # Re-fix link targets (offsets may have shifted from the composed fixup)
    result = _fix_link_targets(result)

    # Record the final link targets for replay
    if record is None:
        insts = disassemble(result)
        final_targets = []
        for i in range(len(insts) - 2):
            i0, i1, i2 = insts[i], insts[i + 1], insts[i + 2]
            if (i0.opcode == 0x60 and i0.operand == "00"
                    and i1.opcode == 0x61 and i2.opcode == 0x57):
                final_targets.append(i1.operand)
        link_targets = final_targets[:num_links] if final_targets else link_targets

    out_record = {
        "jd": jd_rec,
        "link_targets": link_targets,
        "link": lk_rec,
    }
    return result, out_record


@register
class FakeBranchTransform(BaseTransform):
    """
    Heavy FAKE_BRANCH: 24 JUMPDESTs + 12 links (~96 bytes).

    Maximum n-gram disruption variant. Inserts at 36 positions total,
    creating 36 byte-shift breakpoints.
    """

    name = "FAKE_BRANCH"
    description = "Heavy fake control-flow (24 JUMPDESTs + 12 links)"
    estimated_cost = 96

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        return _apply_cfg_spam(bytecode, 24, 12, record)
