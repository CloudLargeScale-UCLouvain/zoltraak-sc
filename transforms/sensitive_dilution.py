"""
SELFDESTRUCT dilution transforms.

Two variants:
- SensitiveGuardTransform: Wrap SELFDESTRUCT/DELEGATECALL with benign control flow (~7B/occ)
- SensitiveDilutionTransform: Full dilution + dead-code shadow (~47B/occ)

Both operate at instruction level with automatic jump target fixup via
evm.insertion.fixup_after_rewrite.
"""

import random
from typing import List, Optional, Set, Tuple

from evm.disassembler import (
    Instruction, disassemble, assemble, normalize_hex,
)
from evm.insertion import fixup_after_rewrite, _report_synthetic_jump
from transforms.base import BaseTransform, register


_WRAPPER_SENTINEL = "dead"


def _find_target_indices(instructions: List[Instruction],
                         target_bytes: List[int]) -> List[int]:
    """Find instruction indices matching any of the target opcodes."""
    return [i for i, inst in enumerate(instructions)
            if inst.opcode in target_bytes]


@register
class SensitiveGuardTransform(BaseTransform):
    """
    Wrap SELFDESTRUCT/DELEGATECALL with benign control flow (~7B per occurrence).

    For each occurrence, insert:
        PUSH1 00  PUSH2 <continue>  JUMPI   ; never fires (condition=0)
        <original opcode>                    ; executes normally
        JUMPDEST                             ; continue target

    The JUMPI never fires (condition=0), so the original opcode executes.
    But the classifier sees an access-control pattern around it.

    All existing PUSH+JUMP targets are automatically fixed after insertion.
    """

    name = "SENSITIVE_GUARD"
    description = "Wrap SELFDESTRUCT/DELEGATECALL with benign control flow"
    estimated_cost = 7

    TARGETS = [0xFF, 0xF4]  # SELFDESTRUCT, DELEGATECALL

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        old_insts = disassemble(bytecode)

        target_indices = _find_target_indices(old_insts, self.TARGETS)
        if not target_indices:
            return bytecode, {"no_targets": True}

        if record is not None:
            selected = record["sel"]
        else:
            selected = target_indices

        # Build new instruction list with guards inserted
        new_insts: List[Instruction] = []
        orig_idx: List[Optional[int]] = []
        wrapper_push_indices: List[int] = []  # indices of sentinel PUSH2s

        wrapped_set = set(selected)
        for i, inst in enumerate(old_insts):
            if i in wrapped_set:
                # Insert: PUSH1 00, PUSH2 <sentinel>, JUMPI before the target
                new_insts.append(Instruction(0, 0x60, "00"))        # PUSH1 00
                orig_idx.append(None)
                wrapper_push_indices.append(len(new_insts))
                new_insts.append(Instruction(0, 0x61, _WRAPPER_SENTINEL))  # PUSH2 <target>
                orig_idx.append(None)
                new_insts.append(Instruction(0, 0x57))              # JUMPI
                orig_idx.append(None)

                # The original opcode
                new_insts.append(inst)
                orig_idx.append(i)

                # JUMPDEST after the target (the continue point)
                new_insts.append(Instruction(0, 0x5B))
                orig_idx.append(None)
            else:
                new_insts.append(inst)
                orig_idx.append(i)

        # Fix wrapper PUSH2 targets: each should point to its paired JUMPDEST
        skip: Set[int] = set()
        from evm.disassembler import recompute_offsets
        new_insts = recompute_offsets(new_insts)

        for push_idx in wrapper_push_indices:
            if push_idx >= len(new_insts):
                continue
            inst = new_insts[push_idx]
            if inst.operand != _WRAPPER_SENTINEL:
                continue
            # Find the next JUMPDEST that is ours (orig_idx is None)
            for j in range(push_idx + 2, len(new_insts)):
                if new_insts[j].opcode == 0x5B and orig_idx[j] is None:
                    new_insts[push_idx] = Instruction(
                        inst.offset, 0x61,
                        f"{new_insts[j].offset:04x}",
                    )
                    skip.add(push_idx)
                    break

        # Fix all existing jump targets
        new_insts = fixup_after_rewrite(old_insts, new_insts, orig_idx, skip)

        # Re-fix wrapper targets after offset shifts from fixup
        for push_idx in wrapper_push_indices:
            if push_idx >= len(new_insts):
                continue
            if orig_idx[push_idx] is not None:
                continue
            for j in range(push_idx + 2, len(new_insts)):
                if new_insts[j].opcode == 0x5B and orig_idx[j] is None:
                    new_insts[push_idx] = Instruction(
                        new_insts[push_idx].offset, 0x61,
                        f"{new_insts[j].offset:04x}",
                    )
                    break

        result = assemble(new_insts)
        return result, {"sel": selected}


@register
class SensitiveDilutionTransform(BaseTransform):
    """
    Full SELFDESTRUCT/DELEGATECALL dilution with dead-code shadows (~47B per occurrence).

    For each occurrence:
    1. Insert access-control guard (PUSH1 00, PUSH2 <continue>, JUMPI)
    2. Insert dead-code shadow block after the target opcode containing
       benign terminators (RETURN, REVERT, STOP) and access-control patterns

    The guard never fires (condition=0), so the original opcode executes.
    The shadow block is wrapped in PUSH2+JUMP (unreachable) and contains:
    - RETURN, REVERT, STOP (benign termination signals)
    - CALLER, PUSH20 <addr>, POP (access-control pattern)

    All existing PUSH+JUMP targets are automatically fixed.
    """

    name = "SENSITIVE_DILUTION"
    description = "Dilute SELFDESTRUCT/DELEGATECALL with guards and dead-code shadows"
    estimated_cost = 47

    TARGETS = [0xFF, 0xF4]  # SELFDESTRUCT, DELEGATECALL

    def apply(self, bytecode: str, budget: int = None,
              record: Optional[dict] = None) -> Tuple[str, dict]:
        bytecode = normalize_hex(bytecode)
        old_insts = disassemble(bytecode)

        target_indices = _find_target_indices(old_insts, self.TARGETS)
        if not target_indices:
            return bytecode, {"no_targets": True}

        if record is not None:
            selected = record["sel"]
            fake_owner = record["fake_owner"]
        else:
            selected = target_indices
            # Seeded RNG (not secrets) so runs are reproducible from the attack
            # seed. This address lives in unreachable shadow code — no semantics.
            fake_owner = random.randbytes(20).hex()

        # Build shadow payload instructions (same for all targets)
        shadow_hex = (
            "6000600000f3"       # PUSH1 00 PUSH1 00 STOP RETURN (unreachable)
            "6000600000fd"       # PUSH1 00 PUSH1 00 STOP REVERT (unreachable)
            "00"                 # STOP
            "33"                 # CALLER
            "73" + fake_owner    # PUSH20 <owner>
            + "50"               # POP
        )
        shadow_insts = disassemble(shadow_hex)

        # Build new instruction list
        new_insts: List[Instruction] = []
        orig_idx: List[Optional[int]] = []
        guard_push_indices: List[int] = []   # PUSH2 sentinel for guard JUMPI
        shadow_push_indices: List[int] = []  # PUSH2 sentinel for shadow JUMP

        wrapped_set = set(selected)
        for i, inst in enumerate(old_insts):
            if i in wrapped_set:
                # Guard: PUSH1 00, PUSH2 <continue>, JUMPI
                new_insts.append(Instruction(0, 0x60, "00"))
                orig_idx.append(None)
                guard_push_indices.append(len(new_insts))
                new_insts.append(Instruction(0, 0x61, _WRAPPER_SENTINEL))
                orig_idx.append(None)
                new_insts.append(Instruction(0, 0x57))  # JUMPI
                orig_idx.append(None)

                # Original target opcode
                new_insts.append(inst)
                orig_idx.append(i)

                # Shadow block: PUSH2 <skip>, JUMP, <shadow_payload>, JUMPDEST
                shadow_push_indices.append(len(new_insts))
                new_insts.append(Instruction(0, 0x61, _WRAPPER_SENTINEL))
                orig_idx.append(None)
                new_insts.append(Instruction(0, 0x56))  # JUMP
                orig_idx.append(None)
                for si in shadow_insts:
                    new_insts.append(Instruction(0, si.opcode, si.operand))
                    orig_idx.append(None)
                # JUMPDEST: both shadow skip and guard continue target
                new_insts.append(Instruction(0, 0x5B))
                orig_idx.append(None)
            else:
                new_insts.append(inst)
                orig_idx.append(i)

        # Resolve sentinel targets
        from evm.disassembler import recompute_offsets
        new_insts = recompute_offsets(new_insts)
        skip: Set[int] = set()

        # Guard PUSH2s: point to the JUMPDEST at end of shadow block
        # Shadow PUSH2s: point to the same JUMPDEST (skip over shadow payload)
        all_sentinel_indices = guard_push_indices + shadow_push_indices
        for push_idx in all_sentinel_indices:
            if push_idx >= len(new_insts):
                continue
            inst = new_insts[push_idx]
            if inst.operand != _WRAPPER_SENTINEL:
                continue
            # Find next JUMPDEST that is ours
            for j in range(push_idx + 2, len(new_insts)):
                if new_insts[j].opcode == 0x5B and orig_idx[j] is None:
                    new_insts[push_idx] = Instruction(
                        inst.offset, 0x61,
                        f"{new_insts[j].offset:04x}",
                    )
                    skip.add(push_idx)
                    break

        # Fix existing jump targets
        new_insts = fixup_after_rewrite(old_insts, new_insts, orig_idx, skip)

        # Re-fix sentinel targets after offset shifts, and register the shadow
        # skip as a synthetic taken-jump with the chain-level JumpTracker.
        #
        # The shadow-skip ``PUSH2 <skip>; JUMP`` is LIVE — executed right after
        # the diluted opcode to jump over the dead shadow payload. Without
        # registering it, a downstream expansion transform that crosses a
        # PUSH-width boundary can desync its operand, and neither that
        # transform's per-step fixup nor JumpTracker.finalize() repairs it ->
        # InvalidJump on-chain (the ga_soft invalid_jump class). Registering it
        # lets finalize() re-resolve the operand from the shadow JUMPDEST's
        # final offset.
        #
        # Only the shadow PUSH2 is registered, NOT the guard PUSH2: the guard is
        # a JUMPI whose condition is always 0, so it is never taken and a stale
        # guard target cannot fault at runtime. Leaving the guard untracked also
        # keeps finalize() from rewriting guard operands on samples whose shadow
        # is already sound, so every currently-valid sample stays byte-identical.
        # _report_synthetic_jump is a no-op unless a capture context is active
        # (i.e. only on the agents' finalize path), so standalone use is unchanged.
        shadow_set = set(shadow_push_indices)
        for push_idx in all_sentinel_indices:
            if push_idx >= len(new_insts):
                continue
            if orig_idx[push_idx] is not None:
                continue
            for j in range(push_idx + 2, len(new_insts)):
                if new_insts[j].opcode == 0x5B and orig_idx[j] is None:
                    new_insts[push_idx] = Instruction(
                        new_insts[push_idx].offset, 0x61,
                        f"{new_insts[j].offset:04x}",
                    )
                    if push_idx in shadow_set:
                        _report_synthetic_jump(push_idx, j)
                    break

        result = assemble(new_insts)
        return result, {"sel": selected, "fake_owner": fake_owner}
