"""
Live NOP weave transforms: insert diverse NOP pairs in live execution paths.

LIVE_NOPS inserts stack-neutral 2-byte NOP sequences after instructions
in executed code paths. It targets three instruction categories:
  - Stack operations: PUSHn, DUPn (data loading)
  - Arithmetic/comparison: ADD, SUB, MUL, LT, EQ, AND, OR, ... (26 opcodes)
  - Calls/storage: CALL, SLOAD, MLOAD, BALANCE, ... (kept as separate variants)

Two additional variants (LIVE_NOP_ARITH, LIVE_NOP_CALL) are available for
backward compatibility and fine-grained control but are not in the default
active set. LIVE_NOPS covers all three categories.

Safety: insertions only happen after instructions with stack_out >= 1,
guaranteeing at least 1 item on the stack. All NOP sequences are stack-neutral
(push 1 value, POP removes it; net effect = 0).

NOP diversity: randomly selects from 5 different 2-byte NOP sequences at
each insertion point to prevent the CNN from learning a single fixed pattern.

Proof of stack-neutrality per NOP type:
  DUP1 POP       — DUP1 requires stack>=1, copies top (+1), POP removes (-1). Net: 0.
  ADDRESS POP    — ADDRESS pushes contract address (+1), POP removes (-1). Net: 0.
  CALLDATASIZE POP — pushes calldata length (+1), POP removes (-1). Net: 0.
  CODESIZE POP   — pushes code size (+1), POP removes (-1). Net: 0.
  GAS POP        — pushes remaining gas (+1), POP removes (-1). Net: 0.

All 5 sequences are safe after any instruction with stack_out >= 1.
The last 4 don't even require stack >= 1 (they push from environment).
None have side effects.
"""

import random
from typing import Dict, List, Optional, Set, Tuple

from evm.disassembler import Instruction, disassemble, assemble, normalize_hex
from evm.opcodes import PUSH_RANGE, DUP_RANGE, OPCODES
from evm import insertion
from evm.insertion import fixup_after_rewrite
from transforms.base import BaseTransform, register


# Stack-neutral 2-byte NOP sequences (first_opcode, POP).
NOP_PALETTE = [
    (0x80, 0x50),  # DUP1 POP
    (0x30, 0x50),  # ADDRESS POP
    (0x36, 0x50),  # CALLDATASIZE POP
    (0x38, 0x50),  # CODESIZE POP
    (0x5A, 0x50),  # GAS POP
]

# --- Opcode sets for each variant ---

# Arithmetic and comparison: all binary/unary ops that produce 1 output
_ARITH_OPCODES = frozenset({
    0x01,  # ADD
    0x02,  # MUL
    0x03,  # SUB
    0x04,  # DIV
    0x05,  # SDIV
    0x06,  # MOD
    0x07,  # SMOD
    0x08,  # ADDMOD
    0x09,  # MULMOD
    0x0A,  # EXP
    0x0B,  # SIGNEXTEND
    0x10,  # LT
    0x11,  # GT
    0x12,  # SLT
    0x13,  # SGT
    0x14,  # EQ
    0x15,  # ISZERO
    0x16,  # AND
    0x17,  # OR
    0x18,  # XOR
    0x19,  # NOT
    0x1A,  # BYTE
    0x1B,  # SHL
    0x1C,  # SHR
    0x1D,  # SAR
    0x20,  # KECCAK256
})

# Calls, storage, and memory reads: external interactions + state access
_CALL_OPCODES = frozenset({
    0xF1,  # CALL
    0xF2,  # CALLCODE
    0xF4,  # DELEGATECALL
    0xFA,  # STATICCALL
    0xF0,  # CREATE
    0xF5,  # CREATE2
    0x54,  # SLOAD
    0x51,  # MLOAD
    0x31,  # BALANCE
    0x3B,  # EXTCODESIZE
    0x3F,  # EXTCODEHASH
    0x47,  # SELFBALANCE
    0x34,  # CALLVALUE
    0x35,  # CALLDATALOAD
    0x36,  # CALLDATASIZE
    0x38,  # CODESIZE
    0x3D,  # RETURNDATASIZE
})


def _apply_nop_weave(bytecode: str, opcode_filter, budget: int = None,
                     record: Optional[dict] = None) -> Tuple[str, dict]:
    """
    Core NOP insertion logic shared by all variants.

    Args:
        bytecode: normalized hex bytecode
        opcode_filter: callable(opcode) -> bool, selects which instructions
                       are safe insertion points
        budget: remaining byte budget
        record: replay record for deterministic re-application
    """
    old_insts = disassemble(bytecode)
    # Byte ranges read by CODECOPY are data, not code: never insert inside them.
    # Looked up through the module so an installed fixup can supply the ranges.
    regions = insertion.find_protected_regions(old_insts)

    # Find safe insertion candidates
    candidates = []
    for i, inst in enumerate(old_insts):
        if i + 1 >= len(old_insts):
            continue
        if any(s <= old_insts[i + 1].offset < e for s, e in regions):
            continue
        if opcode_filter(inst.opcode):
            candidates.append(i + 1)  # Insert BEFORE the next instruction

    if not candidates:
        return bytecode, {"no_targets": True}

    if record is not None:
        if record.get("no_targets"):
            return bytecode, record
        selected = record["sel"]
        nop_choices = record["nops"]
    else:
        max_insertions = len(candidates)
        if budget is not None:
            max_by_budget = (budget - 50) // 2
            max_insertions = min(max_insertions, max(0, max_by_budget))

        if max_insertions <= 0:
            return bytecode, {"no_targets": True}

        if max_insertions < len(candidates):
            selected = sorted(random.sample(candidates, max_insertions))
        else:
            selected = candidates

        nop_choices = {str(pos): random.randint(0, len(NOP_PALETTE) - 1)
                       for pos in selected}

    if not selected:
        return bytecode, {"no_targets": True}

    selected_set = set(selected)

    new_insts: List[Instruction] = []
    orig_idx: List[Optional[int]] = []
    skip: Set[int] = set()

    for i, inst in enumerate(old_insts):
        if i in selected_set:
            nop_type = nop_choices.get(str(i), 0)
            nop_a, nop_b = NOP_PALETTE[nop_type]
            skip.add(len(new_insts))
            new_insts.append(Instruction(0, nop_a))
            orig_idx.append(None)
            skip.add(len(new_insts))
            new_insts.append(Instruction(0, nop_b))
            orig_idx.append(None)
        new_insts.append(inst)
        orig_idx.append(i)

    new_insts = fixup_after_rewrite(old_insts, new_insts, orig_idx, skip)
    result = assemble(new_insts)

    return result, {"sel": selected, "nops": nop_choices}


# ---------------------------------------------------------------------------
# Variant 1: LIVE_NOPS — after PUSHn / DUPn (original)
# ---------------------------------------------------------------------------

@register
class LiveNopsTransform(BaseTransform):
    """Insert diverse NOP pairs after PUSH/DUP/arithmetic/comparison instructions.

    Targets three instruction categories in a single pass:
      - PUSHn / DUPn (stack operations, data loading)
      - Arithmetic and comparison (ADD, MUL, SUB, LT, EQ, AND, ...)
      - Merges the coverage of the former LIVE_NOP_ARITH variant.
    """

    name = "LIVE_NOPS"
    description = "Insert NOP pairs after PUSH/DUP/arithmetic ops in live code"
    estimated_cost = 500

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        return _apply_nop_weave(
            bytecode,
            lambda op: op in PUSH_RANGE or op in DUP_RANGE or op in _ARITH_OPCODES,
            budget, record,
        )


