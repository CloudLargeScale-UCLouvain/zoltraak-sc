"""
Tests for opcode-bucket correctness in the stack simulators
(`_reaches_jump`, `_reaches_codecopy_arg`).

Covers:
- Bucket-consistency: every opcode in any simulator bucket has stack effects
  matching the canonical OPCODES table.
- Spec conformance for opcodes that are easy to put in the wrong bucket:
  * 0-in/1-out env opcodes (ADDRESS, CALLER, CALLVALUE, CHAINID, ...) must not
    be treated as 1-in/1-out, or a jump-target PUSH followed by one of them is
    missed.
  * ADDMOD/MULMOD (0x08/0x09) are 3-in/1-out, not 2-in/1-out.
  * EXTCODECOPY (0x3C) must be in a bucket, or depth tracking drifts.
  * 0xFB is undefined and must not be in the CALL-family bail-out; CREATE2
    (0xF5) must be.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from evm.disassembler import disassemble, Instruction
from evm.opcodes import OPCODES
from evm.insertion import (
    _reaches_jump,
    _persists_to_jump,
    _reaches_codecopy_arg,
    _find_jump_push_indices,
    _find_codecopy_push_indices,
    fixup_after_rewrite,
)


def _hex(*byte_sequences):
    return "".join(s.replace(" ", "") for s in byte_sequences)


# ---------------------------------------------------------------------------
# The buckets, mirrored from insertion.py.  If insertion.py changes, update
# here — the consistency test will catch any drift between the two.
# ---------------------------------------------------------------------------

BUCKETS = {
    "_BIN":   (frozenset((
                  0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                  0x0A, 0x0B, 0x10, 0x11, 0x12, 0x13, 0x14,
                  0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C, 0x1D, 0x20,
              )), 2, 1),
    "_TER3":  (frozenset((0x08, 0x09)), 3, 1),
    "_UN":    (frozenset((
                  0x15, 0x19, 0x31, 0x35, 0x3B, 0x3F, 0x40, 0x51, 0x54,
              )), 1, 1),
    "_STORE2": (frozenset((0x52, 0x53, 0x55)), 2, 0),
    "_PUSH0": (frozenset((
                  0x30, 0x32, 0x33, 0x34, 0x36, 0x38, 0x3A,
                  0x3D, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
                  0x48, 0x58, 0x59, 0x5A,
              )), 0, 1),
}

# CODECOPY (0x39), CALLDATACOPY (0x37), RETURNDATACOPY (0x3E) are 3-in/0-out.
# In _reaches_jump they live in `_COPY3`.  CODECOPY also doubles as the target
# in `_reaches_codecopy_arg`, so it is intentionally handled specially there.
COPY3 = (frozenset((0x37, 0x39, 0x3E)), 3, 0)


# ===================================================================
# Bucket-consistency: simulator buckets must match the OPCODES table
# ===================================================================

class TestBucketConsistency:
    """Every opcode in any bucket has stack_in/stack_out matching OPCODES."""

    @pytest.mark.parametrize("name", sorted(BUCKETS))
    def test_bucket_matches_opcode_table(self, name):
        bucket, expected_in, expected_out = BUCKETS[name]
        for op in bucket:
            assert op in OPCODES, f"{name}: 0x{op:02x} is not a defined opcode"
            spec = OPCODES[op]
            assert spec.stack_in == expected_in, (
                f"{name}: {spec.name} (0x{op:02x}) has stack_in={spec.stack_in}, "
                f"bucket expects {expected_in}"
            )
            assert spec.stack_out == expected_out, (
                f"{name}: {spec.name} (0x{op:02x}) has stack_out={spec.stack_out}, "
                f"bucket expects {expected_out}"
            )

    def test_copy3_matches_opcode_table(self):
        bucket, expected_in, expected_out = COPY3
        for op in bucket:
            spec = OPCODES[op]
            assert spec.stack_in == expected_in
            assert spec.stack_out == expected_out

    def test_buckets_are_disjoint(self):
        """An opcode must not live in two buckets at once."""
        seen = {}
        for name, (bucket, _, _) in BUCKETS.items():
            for op in bucket:
                assert op not in seen, (
                    f"0x{op:02x} appears in both {seen[op]} and {name}"
                )
                seen[op] = name

    def test_bailout_opcodes_are_defined(self):
        """The CALL-family bail-out tuple must contain only defined opcodes."""
        bailout = (0xF0, 0xF1, 0xF2, 0xF4, 0xF5, 0xFA, 0xFF, 0x3C)
        for op in bailout:
            assert op in OPCODES, f"bail-out 0x{op:02x} is not a defined opcode"

    def test_create2_in_bailout_not_0xfb(self):
        """Regression: 0xFB is undefined; CREATE2 is 0xF5."""
        assert 0xF5 in OPCODES and OPCODES[0xF5].name == "CREATE2"
        assert 0xFB not in OPCODES


# ===================================================================
# _reaches_jump: opcodes that are easy to miscategorize
# ===================================================================

class TestReachesJumpRegressions:
    """Each case below must be handled correctly."""

    def test_caller_between_push_and_jump(self):
        """
        PUSH target | CALLER | JUMP

        CALLER (0x33) is pop-0/push-1.  After CALLER, the target is at
        depth 1, not depth 0.  `_reaches_jump` correctly flags it because
        CALLER is tracked as a push (treating it as 1-in/1-out would
        return False at depth 0).

        Stack at JUMP must have target at depth 0, so this PUSH does NOT
        feed JUMP directly — but the test confirms tracking continues
        rather than aborting.
        """
        insts = disassemble(_hex("6005", "33", "56"))
        # PUSH1 5 → depth 0; CALLER → depth 1; JUMP consumes top (CALLER's value).
        # Our PUSH is at depth 1 when JUMP fires: NOT a direct target.
        assert not _reaches_jump(insts, 0)

    def test_push_caller_swap_jump(self):
        """
        PUSH target | CALLER | SWAP1 | JUMP

        After CALLER our value is at depth 1.  SWAP1 swaps depth 0 and 1.
        Now our value is at depth 0 (top).  JUMP sees it.
        """
        insts = disassemble(_hex("6005", "33", "90", "56"))
        assert _reaches_jump(insts, 0), (
            "regression: bucket fix should let tracking survive CALLER"
        )

    def test_address_then_jump_not_target(self):
        """
        PUSH target | ADDRESS | JUMP

        ADDRESS pushes; JUMP pops what ADDRESS pushed.  Our PUSH is at
        depth 1 when JUMP fires — NOT a direct target.  Pre-fix this also
        returned False, but for the wrong reason (treated ADDRESS as
        unary and bailed out).  This test ensures we still return False
        with correct semantics.
        """
        insts = disassemble(_hex("6005", "30", "56"))
        assert not _reaches_jump(insts, 0)

    def test_chainid_then_pop_then_jump(self):
        """
        PUSH target | CHAINID | POP | JUMP

        CHAINID pushes (depth 0→1), POP pops (depth 1→0), JUMP sees
        target on top.  Direct target.
        """
        insts = disassemble(_hex("6005", "46", "50", "56"))
        assert _reaches_jump(insts, 0), (
            "regression: CHAINID must increment depth, POP must decrement"
        )

    def test_addmod_pops_three(self):
        """
        PUSH target | PUSH a | PUSH b | PUSH n | ADDMOD | JUMP

        Stack just before ADDMOD (depth from top): n, b, a, target.
        ADDMOD pops 3 (n,b,a), pushes 1 result.  Target is now at depth 1.
        JUMP pops the result, not target.  So PUSH target is NOT a direct
        target.  Pre-fix `_BIN` would have left `depth` at 1 too, but
        for the wrong reason (pop 1 instead of net pop 2).
        """
        insts = disassemble(_hex("6005", "6001", "6002", "6003", "08", "56"))
        # Verify our PUSH (idx 0) is not a direct target
        assert not _reaches_jump(insts, 0)
        # And the PUSH at idx 3 (n) IS popped by ADDMOD, definitely not a target
        assert not _reaches_jump(insts, 3)

    def test_addmod_underflow_aborts(self):
        """
        PUSH target | PUSH a | ADDMOD | ...

        Only 2 items above-or-equal to target on stack when ADDMOD fires;
        ADDMOD wants 3.  Tracking must abort.
        """
        # PUSH1 5; PUSH1 1; ADDMOD; JUMP
        insts = disassemble(_hex("6005", "6001", "08", "56"))
        # ADDMOD with depth=1 → tracker should bail (depth <= 2)
        assert not _reaches_jump(insts, 0)

    def test_extcodecopy_bails_out(self):
        """
        PUSH target | PUSH a | PUSH b | PUSH c | PUSH d | EXTCODECOPY | JUMP

        EXTCODECOPY pops 4.  Our simulator now bails out (returns False)
        when it sees EXTCODECOPY rather than silently keeping `depth`
        unchanged (which would have wrongly classified target as feeding
        JUMP).
        """
        # PUSH1 5; PUSH1 1; PUSH1 2; PUSH1 3; PUSH1 4; EXTCODECOPY; JUMP
        insts = disassemble(_hex("6005", "6001", "6002", "6003", "6004",
                                 "3c", "56"))
        assert not _reaches_jump(insts, 0)

    def test_simple_direct_target_still_works(self):
        """Sanity: PUSH target | JUMP — a basic positive case still passes."""
        insts = disassemble(_hex("6005", "56"))
        assert _reaches_jump(insts, 0)


# ===================================================================
# _reaches_codecopy_arg: same regressions, codecopy variant
# ===================================================================

class TestReachesCodecopyArgRegressions:

    def test_caller_between_push_and_codecopy(self):
        """
        PUSH offset | CALLER | PUSH dest | CODECOPY

        Stack just before CODECOPY (depth from top): dest, CALLER's val,
        offset.  CODECOPY's offset arg is at depth 1.  Our PUSH offset
        is at depth 2.  So depth=1 → False, depth=2 → True.
        """
        insts = disassemble(_hex("6005", "33", "6000", "39"))
        assert not _reaches_codecopy_arg(insts, 0, target_depth=1)
        assert _reaches_codecopy_arg(insts, 0, target_depth=2)

    def test_addmod_in_codecopy_chain(self):
        """
        PUSH offset | PUSH a | PUSH b | PUSH n | ADDMOD | PUSH dest | CODECOPY

        Stack at CODECOPY (top→down): dest, ADDMOD-result, offset.
        Our PUSH offset is at depth 2 (CODECOPY's size arg).
        """
        insts = disassemble(_hex("6005", "6001", "6002", "6003",
                                 "08", "6000", "39"))
        assert _reaches_codecopy_arg(insts, 0, target_depth=2)

    def test_codecopy_target_detection_picks_up_chainid_path(self):
        """
        End-to-end: a PUSH that feeds CODECOPY through a CHAINID-shifted
        stack must be detected by `_find_codecopy_push_indices`.
        """
        # PUSH1 5 (size); CHAINID; SWAP1; PUSH1 0 (dest); CODECOPY
        # Stack at CODECOPY (top→down): dest, 5(size), CHAINID(offset)
        # Wait: actually stack just before CODECOPY: dest=0(top), then size=5,
        # then offset=chainid.  So our PUSH 5 is at depth 1 → CODECOPY's
        # OFFSET arg.  But its value (5) is small enough to pass the
        # `val > code_size` filter.
        insts = disassemble(_hex("6005", "46", "90", "6000", "39"))
        idx = _find_codecopy_push_indices(insts)
        # Pre-fix: CHAINID was in `_UN` → returned False at depth 0,
        # losing track of the PUSH.  Post-fix: CHAINID pushes, SWAP1
        # restores depth 0, dest pushes (depth 1), CODECOPY sees PUSH 5
        # at depth 1 (offset arg).
        assert 0 in idx, (
            "regression: PUSH-feeding-CODECOPY through CHAINID must be detected"
        )


# ===================================================================
# Strategy-3 persistence guard (testmal_0571 false positive)
# ===================================================================

class TestStrategy3PersistsToJump:
    """
    Regression for the Strategy-3 false positive surfaced by testmal_0571.

    A PUSH carrying a small constant (a memory pointer such as 0x40, a
    storage slot, a mask) can coincidentally equal a JUMPDEST offset created
    by an earlier insertion pass.  Flagging any such PUSH as a return address
    whenever a direct target appears downstream before the JUMP would remap
    its operand and corrupt the constant.

    The `_persists_to_jump` guard prevents this: a constant consumed by MLOAD
    (or any opcode) before the jump is NOT a return address and is left
    alone; a genuine return address that survives on the stack to the JUMP
    is still flagged.

    Reproducer (instruction indices in parentheses):

        (0) PUSH1 0x0a    ; memory pointer; 0x0a is ALSO a JUMPDEST offset
        (1) MLOAD         ; consumes the pointer at depth 0
        (2) PUSH2 0x000c  ; return address (JUMPDEST at 0x0c), buried by ...
        (3) PUSH2 0x000e  ; direct call target (JUMPDEST at 0x0e)
        (4) JUMP
        (5) JUMPDEST @0x0a (6) STOP
        (7) JUMPDEST @0x0c (8) STOP
        (9) JUMPDEST @0x0e (10) STOP
    """

    REPRO = "600a5161000c61000e565b005b005b00"

    def test_memptr_value_really_collides_with_a_jumpdest(self):
        """Precondition: the pointer value 0x0a is a real JUMPDEST offset, so
        the value-match check (necessary condition of Strategy 3) passes."""
        insts = disassemble(self.REPRO)
        jd = {i.offset for i in insts if i.opcode == 0x5B}
        assert 0x0a in jd
        assert int(insts[0].operand, 16) == 0x0a

    def test_persists_distinguishes_pointer_from_return_address(self):
        """The predicate that drives the fix: the pointer is consumed (False),
        the return address survives to the JUMP at depth>0 (True)."""
        insts = disassemble(self.REPRO)
        assert not _persists_to_jump(insts, 0)   # PUSH1 0x0a → MLOAD consumes
        assert _persists_to_jump(insts, 2)        # PUSH2 0x0c survives to JUMP

    def test_strategy3_does_not_flag_memory_pointer(self):
        """The memory pointer must not be classified as a jump target, while
        the real return address and direct target still are."""
        insts = disassemble(self.REPRO)
        res = _find_jump_push_indices(insts)
        assert 0 not in res, "memory pointer wrongly flagged as jump target"
        assert 2 in res, "return-address PUSH must still be detected"
        assert 3 in res, "direct-target PUSH must still be detected"

    def test_fixup_preserves_memptr_and_remaps_real_targets(self):
        """End-to-end through `fixup_after_rewrite`: inserting a JUMPDEST at
        the front shifts every original JUMPDEST by +1.  The memory-pointer
        operand must stay 0x0a; the return address (0x0c→0x0d) and direct
        target (0x0e→0x0f) must be remapped."""
        old = disassemble(self.REPRO)
        new = [Instruction(0, 0x5B)] + list(old)      # JUMPDEST at the front
        orig_idx = [None] + list(range(len(old)))
        fixed = fixup_after_rewrite(old, new, orig_idx, {0})
        # new[1]=old[0] pointer, new[3]=old[2] ret-addr, new[4]=old[3] direct
        assert fixed[1].operand == "0a", (
            "regression: memory pointer 0x0a corrupted by Strategy 3 remap"
        )
        assert fixed[3].operand == "000d", "return address must track its JUMPDEST"
        assert fixed[4].operand == "000f", "direct target must track its JUMPDEST"

    def test_pointer_consumed_by_sload_also_skipped(self):
        """Generalization beyond MLOAD: a value consumed by SLOAD (storage
        slot) is likewise not a jump target even if it matches a JUMPDEST."""
        # PUSH1 0x0a ; SLOAD ; PUSH2 0x000c ; PUSH2 0x000e ; JUMP ; <JDs>
        insts = disassemble("600a5461000c61000e565b005b005b00")
        assert not _persists_to_jump(insts, 0)        # SLOAD consumes the slot
        assert 0 not in _find_jump_push_indices(insts)


# ===================================================================
# Buried return address survives DUP/KECCAK arg-encoding (testmal_0171)
# ===================================================================

class TestBuriedReturnAddressPersists:
    """
    Regression for the false NEGATIVE surfaced by testmal_0171.

    A Solidity internal call pushes a return address, then *buries* it under
    the call's ABI-encoded arguments (DUP / MSTORE / KECCAK256) before the
    helper-call JUMP.  The return address survives on the stack to that JUMP,
    so it IS a jump target and must be remapped when bytes shift.

    A long-range single-value stack simulation drifts through the DUP/MSTORE/
    KECCAK churn and wrongly reports the return address as "consumed", which
    leaves its operand un-fixed -> `invalid jump destination` once a transform
    (e.g. LIVE_NOPS) moves the target JUMPDEST.  `_persists_to_jump` must
    instead recognise that the value was buried (DUP) and treat it as a
    target.

    Reproducer (the return address is buried by DUP2, then KECCAK256 fires):

        (0) PUSH2 0x0009   ; return address (JUMPDEST at 0x09)
        (1) DUP2           ; buries it under the call args
        (2) KECCAK256      ; arg-hash; would "consume" it under a drifting sim
        (3) PUSH2 0x000a   ; helper entry (direct target, JUMPDEST at 0x0a)
        (4) JUMP
        (5) JUMPDEST@0x09 (6) JUMPDEST@0x0a (7) STOP
    """

    REPRO = "610009812061000a565b5b00"

    def test_buried_return_address_persists(self):
        insts = disassemble(self.REPRO)
        # Not a *direct* target (it is buried, not on top at the JUMP) ...
        assert not _reaches_jump(insts, 0)
        # ... but it persists to the JUMP, so it IS a jump target.
        assert _persists_to_jump(insts, 0)

    def test_buried_return_address_is_detected(self):
        insts = disassemble(self.REPRO)
        res = _find_jump_push_indices(insts)
        assert 0 in res, "buried return address must be detected as a jump target"
        assert 3 in res, "helper-entry direct target must be detected"

    def test_buried_return_address_is_remapped_on_shift(self):
        """End-to-end: a byte shift must re-anchor the buried return address,
        not leave it pointing at the old (now non-JUMPDEST) offset."""
        old = disassemble(self.REPRO)
        new = [Instruction(0, 0x5B)] + list(old)      # JUMPDEST at the front (+1 byte)
        orig_idx = [None] + list(range(len(old)))
        fixed = fixup_after_rewrite(old, new, orig_idx, {0})
        # JUMPDESTs moved 0x09->0x0a (ret) and 0x0a->0x0b (helper).
        assert fixed[1].operand == "000a", (
            "regression: buried return address left un-remapped -> invalid jump"
        )
        assert fixed[4].operand == "000b", "helper target must track its JUMPDEST"
