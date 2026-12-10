"""
Code-rewriting transforms: modify existing bytecode patterns (not dead-code injection).

These transforms rewrite actual code patterns, breaking byte n-gram alignment.
Particularly effective against CNN-based classifiers that learn local byte patterns.

- AddManipTransform: Replace ADD with DUP1 POP × N + ADD (~80B)
- AddRewriteTransform: Replace ADD with two's-complement equivalent (~120B)
- SelectorSplitTransform: Obfuscate function selector check patterns (~30B)
- JumpSplitTransform: Split PUSH+JUMPI address into computed value (~60B)

All transforms use fixup_after_rewrite for correct jump target adjustment.
"""

import random
from typing import List, Optional, Set, Tuple

from evm.disassembler import Instruction, disassemble, assemble, normalize_hex, recompute_offsets
from evm.opcodes import get_push_size, PUSH_RANGE
from evm import insertion
from evm.insertion import (
    fixup_after_rewrite, _find_jump_push_indices, _report_adjust,
)
from transforms.base import BaseTransform, register


# ---------------------------------------------------------------------------
# ADD_REWRITE — Replace ADD with two's-complement equivalent
# ---------------------------------------------------------------------------

def _find_add_instructions(instructions: List[Instruction]) -> List[int]:
    """Find indices of ADD (0x01) instructions."""
    return [i for i, inst in enumerate(instructions) if inst.opcode == 0x01]


def _is_split_add(insts: List[Instruction], add_idx: int) -> bool:
    """
    Detect whether the ADD at ``add_idx`` is the ADD of a JUMP_SPLIT split
    (``PUSH a ; PUSH1 r ; ADD ; JUMPI``, NOP-tolerant between components).

    Used by ``ADD_REWRITE`` to exclude such ADDs from its eligible set:
    rewriting the ADD into an 11-opcode sequence would hide the split
    pattern from the strategy-(d) detector in ``evm/insertion.py``.
    """
    if add_idx <= 0 or add_idx + 1 >= len(insts):
        return False
    NOP_PAIRS = frozenset({
        (0x80, 0x50), (0x30, 0x50), (0x36, 0x50),
        (0x38, 0x50), (0x5A, 0x50),
    })

    def step_back(k: int) -> int:
        while k > 0:
            if insts[k].opcode == 0x5B:
                k -= 1
                continue
            if (k - 1 >= 0
                    and (insts[k - 1].opcode, insts[k].opcode) in NOP_PAIRS):
                k -= 2
                continue
            return k
        return k

    def step_forward(k: int) -> int:
        while k < len(insts):
            if insts[k].opcode == 0x5B:
                k += 1
                continue
            if (k + 1 < len(insts)
                    and (insts[k].opcode, insts[k + 1].opcode) in NOP_PAIRS):
                k += 2
                continue
            return k
        return k

    prev_idx = step_back(add_idx - 1)
    # Accept any PUSH for the r-component (PUSH_EXTEND may have extended
    # the original PUSH1 r to PUSH2+).
    if prev_idx < 0 or get_push_size(insts[prev_idx].opcode) == 0:
        return False
    # Tight filter: JUMP_SPLIT always picks r in [1, 255]; zero-extension
    # preserves the value.  A computed-jump pattern whose small summand
    # exceeds 255 is therefore not a JUMP_SPLIT split.
    try:
        r_val = int(insts[prev_idx].operand or "0", 16)
    except ValueError:
        return False
    if r_val == 0 or r_val > 0xFF:
        return False
    next_idx = step_forward(add_idx + 1)
    if next_idx >= len(insts) or insts[next_idx].opcode != 0x57:
        return False
    # Also require a PUSH two positions before the r-PUSH (the split's
    # leading PUSH).  This tightens the match: a PUSH followed by ADD
    # followed by JUMPI can arise from plain arithmetic too; only the full
    # split shape has ``PUSH a ; (noops) ; PUSH r ; (noops) ; ADD``.
    a_idx = step_back(prev_idx - 1)
    if a_idx < 0 or get_push_size(insts[a_idx].opcode) == 0:
        return False
    return True


@register
class AddRewriteTransform(BaseTransform):
    """
    Replace ADD with two's-complement equivalent (~120B).

    Each ADD (a+b) is replaced with:
        PUSH1 00, SWAP1, SUB, SWAP1, NOT, PUSH1 01, ADD, SWAP1, DUP1, POP, SUB

    Equivalence proof (a+b) — note EVM SUB = top - second:
        Stack:     [a, b, ...]
        PUSH1 00:  [0, a, b, ...]
        SWAP1:     [a, 0, b, ...]
        SUB:       [a-0, b, ...] = [a, b, ...]  (identity)
        SWAP1:     [b, a, ...]
        NOT:       [~b, a, ...]
        PUSH1 01:  [1, ~b, a, ...]
        ADD:       [(~b+1), a, ...] = [-b, a, ...]  (two's complement negate)
        SWAP1:     [a, -b, ...]
        DUP1:      [a, a, -b, ...]
        POP:       [a, -b, ...]              (no-op padding)
        SUB:       [a-(-b), ...] = [a+b, ...]

    Selection probability: 1/3 per eligible ADD occurrence.  ADDs that
    form the arithmetic inside a JUMP_SPLIT split (``PUSH a ; PUSH1 r ;
    ADD ; JUMPI``) are excluded; rewriting them would hide the split
    pattern from the subsequent address-fixup pass.
    """

    name = "ADD_REWRITE"
    description = "Replace ADD with two's-complement equivalent (11 opcodes)"
    estimated_cost = 120

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        old_insts = disassemble(bytecode)

        add_indices = [
            i for i in _find_add_instructions(old_insts)
            if not _is_split_add(old_insts, i)
        ]
        if not add_indices:
            return bytecode, {"no_targets": True}

        if record is not None:
            if record.get("no_targets"):
                return bytecode, record
            selected = record["sel"]
        else:
            selected = [i for i in add_indices if random.randint(1, 3) == 1]

        if not selected:
            return bytecode, {"no_targets": True}

        # Replacement: PUSH1 00, SWAP1, SUB, SWAP1, NOT, PUSH1 01, ADD, SWAP1, DUP1, POP, SUB
        replacement_hex = "60009003901960010190805003"
        replacement_insts = disassemble(replacement_hex)

        new_insts: List[Instruction] = []
        orig_idx: List[Optional[int]] = []
        skip: Set[int] = set()
        selected_set = set(selected)

        for i, inst in enumerate(old_insts):
            if i in selected_set:
                for ri in replacement_insts:
                    skip.add(len(new_insts))
                    new_insts.append(Instruction(0, ri.opcode, ri.operand))
                    orig_idx.append(None)
            else:
                new_insts.append(inst)
                orig_idx.append(i)

        new_insts = fixup_after_rewrite(old_insts, new_insts, orig_idx, skip)
        result = assemble(new_insts)

        return result, {"sel": selected}


# ---------------------------------------------------------------------------
# SELECTOR_SPLIT — Obfuscate function selector check patterns
# ---------------------------------------------------------------------------

def _find_func_sig_patterns(instructions: List[Instruction]) -> List[dict]:
    """
    Find function selector check patterns: DUPn PUSH4 <sig> EQ PUSH JUMPI.
    """
    patterns = []
    i = 0
    while i < len(instructions) - 4:
        inst0 = instructions[i]
        inst1 = instructions[i + 1]
        inst2 = instructions[i + 2]
        inst3 = instructions[i + 3]
        inst4 = instructions[i + 4] if i + 4 < len(instructions) else None

        is_dup = 0x80 <= inst0.opcode <= 0x8F
        is_push4 = inst1.opcode == 0x63 and len(inst1.operand) == 8
        is_eq = inst2.opcode == 0x14
        is_push = inst3.opcode in PUSH_RANGE if inst3 else False
        is_jumpi = inst4.opcode == 0x57 if inst4 else False

        if is_dup and is_push4 and is_eq and is_push and is_jumpi:
            patterns.append({
                "index": i,
                "push4_index": i + 1,
                "sig": inst1.operand,
            })
            i += 5
        else:
            i += 1
    return patterns


@register
class SelectorSplitTransform(BaseTransform):
    """
    Obfuscate function selector check patterns (~30B).

    Transforms: DUP PUSH4 <sig> EQ PUSH JUMPI
    Into:       DUP PUSH4 <sig-offset> PUSH4 <offset> ADD EQ PUSH JUMPI

    The function signature is split: original value is replaced with
    (sig - random_offset), and PUSH4 <random_offset> ADD is inserted
    to reconstruct the original at runtime.
    """

    name = "SELECTOR_SPLIT"
    description = "Obfuscate function selector check patterns"
    estimated_cost = 30

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        old_insts = disassemble(bytecode)

        patterns = _find_func_sig_patterns(old_insts)
        if not patterns:
            return bytecode, {"no_targets": True}

        if record is not None:
            if record.get("no_targets"):
                return bytecode, record
            transforms_data = record.get("transforms", {})
        else:
            transforms_data = {}

        new_insts: List[Instruction] = []
        orig_idx: List[Optional[int]] = []
        skip: Set[int] = set()

        # Track which PUSH4 indices we're replacing
        replace_map = {}
        for pattern in patterns:
            push4_idx = pattern["push4_index"]
            sig_hex = pattern["sig"]
            sig_int = int(sig_hex, 16)

            key = str(push4_idx)
            if key in transforms_data:
                rand_offset = transforms_data[key]
            else:
                max_off = min(sig_int - 1, 0xFFFFFF) if sig_int > 1 else 0
                if max_off <= 0:
                    continue
                rand_offset = random.randint(1, max_off)
                transforms_data[key] = rand_offset

            new_sig = (sig_int - rand_offset) % (2**32)
            replace_map[push4_idx] = (new_sig, rand_offset)

        for i, inst in enumerate(old_insts):
            if i in replace_map:
                new_sig, rand_offset = replace_map[i]
                # PUSH4 <new_sig>
                new_insts.append(Instruction(0, 0x63, f"{new_sig:08x}"))
                orig_idx.append(i)
                # PUSH4 <offset>
                skip.add(len(new_insts))
                new_insts.append(Instruction(0, 0x63, f"{rand_offset:08x}"))
                orig_idx.append(None)
                # ADD
                skip.add(len(new_insts))
                new_insts.append(Instruction(0, 0x01))
                orig_idx.append(None)
            else:
                new_insts.append(inst)
                orig_idx.append(i)

        new_insts = fixup_after_rewrite(old_insts, new_insts, orig_idx, skip)
        result = assemble(new_insts)

        return result, {"transforms": transforms_data}


# ---------------------------------------------------------------------------
# JUMP_SPLIT — Split PUSH+JUMPI address into computed value
# ---------------------------------------------------------------------------

def _find_push_jumpi_pairs(instructions: List[Instruction]) -> List[dict]:
    """Find PUSHn + JUMPI pairs where the push value can be split."""
    pairs = []
    for i in range(len(instructions) - 1):
        inst = instructions[i]
        next_inst = instructions[i + 1]

        if inst.opcode in PUSH_RANGE and next_inst.opcode == 0x57:
            try:
                push_val = int(inst.operand, 16) if inst.operand else 0
                if push_val > 1:
                    pairs.append({
                        "index": i,
                        "push_opcode": inst.opcode,
                        "push_value": push_val,
                        "operand": inst.operand,
                    })
            except ValueError:
                pass
    return pairs


@register
class JumpSplitTransform(BaseTransform):
    """
    Split PUSH+JUMPI address computation (~60B).

    Transforms: PUSH <addr> JUMPI
    Into:       PUSH <addr-offset> PUSH1 <offset> ADD JUMPI

    The jump target address is split into two parts that are added
    at runtime. Semantically identical but breaks the byte pattern
    around jump instructions.

    Note: The fixup pass will update the original PUSH operand to
    reflect moved JUMPDESTs. The split is applied on top of the
    already-fixed value so the final computed target is correct.
    """

    name = "JUMP_SPLIT"
    description = "Split PUSH+JUMPI addresses into computed values"
    estimated_cost = 60

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        old_insts = disassemble(bytecode)

        pairs = _find_push_jumpi_pairs(old_insts)
        if not pairs:
            return bytecode, {"no_targets": True}

        if record is not None:
            if record.get("no_targets"):
                return bytecode, record
            transforms_data = record.get("transforms", {})
        else:
            transforms_data = {}

        # Collect which indices to split and their offsets
        split_map = {}
        for pair in pairs:
            orig_idx_val = pair["index"]
            push_val = pair["push_value"]
            key = str(orig_idx_val)

            if key in transforms_data:
                rand_offset = transforms_data[key]
            else:
                max_offset = min(push_val - 1, 255)
                if max_offset <= 0:
                    continue
                rand_offset = random.randint(1, max_offset)
                transforms_data[key] = rand_offset

            split_map[orig_idx_val] = rand_offset

        # First: do the fixup pass to get correct absolute targets
        # Then split the targets. We build the new instruction list in two phases.

        # Phase 1: Build expanded instruction list (add PUSH1+ADD after each split PUSH)
        new_insts: List[Instruction] = []
        orig_idx_list: List[Optional[int]] = []
        skip: Set[int] = set()

        for i, inst in enumerate(old_insts):
            new_insts.append(inst)
            orig_idx_list.append(i)

            if i in split_map:
                rand_offset = split_map[i]
                # Insert PUSH1 <offset> ADD after the PUSH
                skip.add(len(new_insts))
                new_insts.append(Instruction(0, 0x60, f"{rand_offset:02x}"))
                orig_idx_list.append(None)
                skip.add(len(new_insts))
                new_insts.append(Instruction(0, 0x01))  # ADD
                orig_idx_list.append(None)

        # Phase 2: Fixup all jump targets (including the ones we're splitting)
        new_insts = fixup_after_rewrite(old_insts, new_insts, orig_idx_list, skip)

        # Phase 3: Now subtract rand_offset from each split PUSH operand
        # (fixup set the operand to the correct absolute target; we split it)
        for i, oi in enumerate(orig_idx_list):
            if oi is not None and oi in split_map:
                inst = new_insts[i]
                if inst.opcode not in PUSH_RANGE:
                    continue
                try:
                    current_val = int(inst.operand, 16) if inst.operand else 0
                except ValueError:
                    continue
                rand_offset = split_map[oi]
                new_val = current_val - rand_offset
                if new_val < 0:
                    continue
                operand_len = len(inst.operand)
                new_insts[i] = Instruction(
                    inst.offset, inst.opcode,
                    f"{new_val:0{operand_len}x}",
                )
                # chain-tracking: this original jump-target PUSH (index i) now
                # stores (target_offset - rand_offset); ADD reconstructs it.
                _report_adjust(i, rand_offset)

        result = assemble(new_insts)
        return result, {"transforms": transforms_data}


# ---------------------------------------------------------------------------
# PUSH_EXTEND — Zero-extend PUSHn operands to PUSHn+1
# ---------------------------------------------------------------------------

@register
class PushExtendTransform(BaseTransform):
    """
    Zero-extend ALL PUSH operands: PUSHn val → PUSHn+1 00val (budget-adaptive).

    PUSH1 0xFF (bytes: 60 FF) becomes PUSH2 0x00FF (bytes: 61 00 FF).
    Both push the same uint256 value, but the byte pattern changes:
    the opcode byte itself changes (0x60→0x61) and a 0x00 byte is inserted.

    This breaks CNN 5-byte windows at every modified PUSH in live code.
    Each replacement costs only 1 extra byte but disrupts two things:
    the opcode-level byte pattern AND the positional alignment of
    everything after.

    Dense mode: extends ALL eligible PUSHes (not 1/3). Since ~50% of EVM
    instructions are PUSHn, this changes ~25% of all original bytes and
    shifts every subsequent byte position. Budget-adaptive: caps the
    number of extensions if remaining budget is tight.

    Jump-target PUSHes are excluded (handled by fixup_after_rewrite).
    PUSH32 cannot be extended (already max width).
    """

    name = "PUSH_EXTEND"
    description = "Zero-extend ALL PUSH operands (PUSHn -> PUSHn+1)"
    estimated_cost = 200  # budget-adaptive, varies by contract size

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        old_insts = disassemble(bytecode)

        # Find jump-target PUSHes to exclude
        jump_pushes = _find_jump_push_indices(old_insts)
        # Byte ranges read by CODECOPY are data, not code: never widen a "PUSH"
        # that overlaps them. Looked up through the module so an installed fixup
        # can supply the ranges.
        regions = insertion.find_protected_regions(old_insts)

        # Find extensible PUSHes: PUSHn where n < 32 and not a jump target
        eligible = []
        for i, inst in enumerate(old_insts):
            if inst.opcode not in PUSH_RANGE:
                continue
            if any(inst.offset < e and s < inst.offset + inst.size for s, e in regions):
                continue
            push_n = inst.opcode - 0x5F  # PUSH1=1, PUSH2=2, ..., PUSH32=32
            if push_n >= 32:
                continue  # PUSH32 cannot be extended
            if i in jump_pushes:
                continue  # Don't touch jump targets
            eligible.append(i)

        if not eligible:
            return bytecode, {"no_targets": True}

        if record is not None:
            if record.get("no_targets"):
                return bytecode, record
            selected = record["sel"]
        else:
            # Dense mode: select ALL eligible, budget-adaptive
            max_extensions = len(eligible)
            if budget is not None:
                max_by_budget = budget - 50  # 1 byte per extension, keep 50B margin
                max_extensions = min(max_extensions, max(0, max_by_budget))

            if max_extensions <= 0:
                return bytecode, {"no_targets": True}

            if max_extensions < len(eligible):
                selected = random.sample(eligible, max_extensions)
            else:
                selected = list(eligible)

        if not selected:
            return bytecode, {"no_targets": True}

        selected_set = set(selected)

        # Build new instruction list with extended PUSHes
        new_insts: List[Instruction] = []
        orig_idx: List[Optional[int]] = []
        skip: Set[int] = set()

        for i, inst in enumerate(old_insts):
            if i in selected_set:
                # Extend: PUSHn → PUSHn+1 with zero-padded operand
                new_opcode = inst.opcode + 1
                new_operand = "00" + (inst.operand or "00")
                new_insts.append(Instruction(0, new_opcode, new_operand))
                orig_idx.append(i)
            else:
                new_insts.append(inst)
                orig_idx.append(i)

        new_insts = fixup_after_rewrite(old_insts, new_insts, orig_idx, skip)
        result = assemble(new_insts)

        return result, {"sel": selected}
