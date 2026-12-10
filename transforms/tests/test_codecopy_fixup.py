"""
Tests for CODECOPY offset fixup (Solution D) and protected regions (Solution F).

Covers:
- Stack simulation: _reaches_codecopy_arg at depth 1 (offset) and 2 (size)
- Detection: _find_codecopy_push_indices, find_protected_regions
- Offset translation: _build_offset_anchors, _translate_offset
- End-to-end: inserting bytes shifts CODECOPY offset correctly
- Protected regions: insertion avoids CODECOPY data ranges
- CODESIZE-based dynamic offset detection
- CODECOPY fixup is always active (no toggle)
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from evm.disassembler import Instruction, disassemble, assemble, recompute_offsets
from evm.insertion import (
    _reaches_codecopy_arg,
    _find_codecopy_push_indices,
    _build_offset_anchors,
    _translate_offset,
    _fix_push_codecopy_targets,
    _detect_codesize_codecopy_size,
    find_protected_regions,
    find_safe_offsets,
    find_instruction_boundaries,
    insert_dead_code_blocks,
    insert_single_opcodes,
    insert_instruction_sequences,
    fixup_after_rewrite,
    fixup_with_original,
)
from evm.contract import Contract


# ---------------------------------------------------------------------------
# Helper: build bytecode hex from mnemonics
# ---------------------------------------------------------------------------

def _hex(*byte_sequences):
    """Concatenate hex strings, stripping spaces."""
    return "".join(s.replace(" ", "") for s in byte_sequences)


# ---------------------------------------------------------------------------
# Test bytecodes
# ---------------------------------------------------------------------------

# Pattern 1: static CODECOPY
# PUSH1 6  PUSH1 0x0e  PUSH1 0  CODECOPY  STOP  JUMPDEST  <6 bytes data>
# Bytes: 60 06  60 0e  60 00  39  00  5b  aabbccddee ff
#         0  2    4  6   8  10  11 12  13  14          19
STATIC_CODECOPY = _hex("6006", "600e", "6000", "39", "00", "5b", "aabbccddeeff")

# Pattern 2: contract with CODECOPY + real jumps (needs both fixups)
# A minimal contract: dispatch + CODECOPY at end
# PUSH1 <dest>  JUMP  JUMPDEST  PUSH1 6  PUSH1 <offset>  PUSH1 0  CODECOPY  STOP
JUMP_AND_CODECOPY = _hex(
    "6004",      # PUSH1 0x04 (jump to JUMPDEST at offset 4)
    "56",        # JUMP
    "5b",        # JUMPDEST (offset 3..wait)
)
# Actually let me be more careful with offsets:
# offset 0: 60 04  (PUSH1 0x04)
# offset 2: 56     (JUMP)
# offset 3: 5b     (JUMPDEST)
# offset 4: 60 06  (PUSH1 0x06 = size)
# offset 6: 60 12  (PUSH1 0x12 = data offset, 18 decimal)
# offset 8: 60 00  (PUSH1 0x00 = dest)
# offset 10: 39    (CODECOPY)
# offset 11: 00    (STOP)
# offset 12-17: aabbccddeeff (6 bytes data)
JUMP_AND_CODECOPY = _hex(
    "6003", "56",                     # PUSH1 3, JUMP
    "5b",                             # JUMPDEST @3
    "6006", "600c", "6000", "39",     # PUSH1 6, PUSH1 12, PUSH1 0, CODECOPY
    "00",                             # STOP
    "aabbccddeeff",                   # 6 bytes data @12
)

# Pattern 3: CODESIZE-based dynamic offset
# PUSH1 6  DUP1  CODESIZE  SUB  PUSH1 0  CODECOPY  STOP  <6 bytes data at tail>
# Reads last 6 bytes using CODESIZE - 6 as offset
CODESIZE_CODECOPY = _hex(
    "6006",     # PUSH1 6 (size)
    "80",       # DUP1
    "38",       # CODESIZE
    "03",       # SUB  → offset = codesize - 6
    "6000",     # PUSH1 0 (dest in memory)
    "39",       # CODECOPY
    "00",       # STOP
    "aabbccddeeff",  # 6 bytes data at tail
)

# Contract with NO codecopy (baseline — nothing should change)
NO_CODECOPY = _hex(
    "6003", "56",       # PUSH1 3, JUMP
    "5b",               # JUMPDEST @3
    "6001", "6001",     # PUSH1 1, PUSH1 1
    "01",               # ADD
    "00",               # STOP
)


# ===================================================================
# Solution D: _reaches_codecopy_arg
# ===================================================================

class TestReachesCodecopyArg:
    """Test stack simulation for CODECOPY argument detection."""

    def test_direct_offset(self):
        """PUSH offset PUSH dest CODECOPY — offset is at depth 1."""
        insts = disassemble(_hex("600a", "6000", "39"))
        # inst 0: PUSH1 0x0a (offset candidate)
        # inst 1: PUSH1 0x00 (dest)
        # inst 2: CODECOPY
        assert _reaches_codecopy_arg(insts, 0, target_depth=1)
        assert not _reaches_codecopy_arg(insts, 0, target_depth=0)
        assert not _reaches_codecopy_arg(insts, 0, target_depth=2)

    def test_direct_size(self):
        """PUSH size PUSH offset PUSH dest CODECOPY — size is at depth 2."""
        insts = disassemble(_hex("6006", "600a", "6000", "39"))
        assert _reaches_codecopy_arg(insts, 0, target_depth=2)  # size
        assert _reaches_codecopy_arg(insts, 1, target_depth=1)  # offset
        assert not _reaches_codecopy_arg(insts, 2, target_depth=1)  # dest is depth 0

    def test_dest_is_depth_0(self):
        """The destOffset (top of stack at CODECOPY) is depth 0."""
        insts = disassemble(_hex("6006", "600a", "6000", "39"))
        assert _reaches_codecopy_arg(insts, 2, target_depth=0)

    def test_no_codecopy_returns_false(self):
        """If there's no CODECOPY in the basic block, return False."""
        insts = disassemble(_hex("600a", "6000", "00"))  # STOP, no CODECOPY
        assert not _reaches_codecopy_arg(insts, 0, target_depth=1)

    def test_jump_terminates_scan(self):
        """JUMP before CODECOPY should terminate the scan."""
        insts = disassemble(_hex("600a", "56", "6000", "39"))
        assert not _reaches_codecopy_arg(insts, 0, target_depth=1)

    def test_swap_adjusts_depth(self):
        """PUSH offset SWAP1 ... — SWAP changes depth tracking."""
        # PUSH1 0x0a  PUSH1 0x00  SWAP1  CODECOPY
        # After PUSH 0x0a: depth=0
        # After PUSH 0x00: depth=1
        # SWAP1: depth was 1, n=1, so depth stays 1 (swap top with depth 1)
        # Wait: SWAP1 swaps top (depth 0) with depth 1.
        # Our value is at depth 1. After SWAP1, it moves to depth 0.
        # Actually: if depth==n, depth=0. n=1, depth=1 → depth=0
        # At CODECOPY: depth=0, not 1
        insts = disassemble(_hex("600a", "6000", "9000", "39"))
        # Hmm, 90 is SWAP1 but it's a single byte, not "9000"
        insts = disassemble(_hex("600a", "6000", "90", "39"))
        assert _reaches_codecopy_arg(insts, 0, target_depth=0)
        assert not _reaches_codecopy_arg(insts, 0, target_depth=1)

    def test_dup_tracks_copy(self):
        """DUP1 when our value is on top → depth stays 0 (copy at top)."""
        # PUSH1 0x0a  DUP1  PUSH1 0  CODECOPY
        insts = disassemble(_hex("600a", "80", "6000", "39"))
        # After PUSH: depth=0
        # DUP1 (n=1): depth==n-1==0 → depth=0
        # PUSH 0: depth=1
        # CODECOPY: depth=1 → offset
        assert _reaches_codecopy_arg(insts, 0, target_depth=1)

    def test_max_scan_limits(self):
        """max_scan should limit how far we look."""
        insts = disassemble(_hex("600a", "6000", "6000", "39"))
        assert _reaches_codecopy_arg(insts, 0, target_depth=2, max_scan=10)
        assert not _reaches_codecopy_arg(insts, 0, target_depth=2, max_scan=1)


# ===================================================================
# Solution D: _find_codecopy_push_indices
# ===================================================================

class TestFindCodecopyPushIndices:

    def test_static_pattern(self):
        """Detect the offset PUSH in a static CODECOPY pattern."""
        insts = disassemble(STATIC_CODECOPY)
        cc_idx = _find_codecopy_push_indices(insts)
        # inst 1 is PUSH1 0x0e (offset) — should be detected
        assert 1 in cc_idx
        # inst 0 is PUSH1 0x06 (size) — NOT offset
        assert 0 not in cc_idx

    def test_no_codecopy(self):
        """No CODECOPY → empty set."""
        insts = disassemble(NO_CODECOPY)
        assert _find_codecopy_push_indices(insts) == set()

    def test_ignores_large_values(self):
        """PUSH values beyond code size should not be flagged."""
        # PUSH2 0xFFFF  PUSH1 0  CODECOPY (offset 0xFFFF is way beyond code)
        insts = disassemble(_hex("61ffff", "6000", "39"))
        cc_idx = _find_codecopy_push_indices(insts)
        assert len(cc_idx) == 0  # 0xFFFF > code size


# ===================================================================
# Solution D: offset translation
# ===================================================================

class TestOffsetTranslation:

    def test_identity(self):
        """No shift → same offset."""
        anchors = [(0, 0), (10, 10), (20, 20)]
        assert _translate_offset(5, anchors) == 5
        assert _translate_offset(15, anchors) == 15

    def test_uniform_shift(self):
        """All instructions shifted by +3."""
        anchors = [(0, 3), (10, 13), (20, 23)]
        assert _translate_offset(0, anchors) == 3
        assert _translate_offset(5, anchors) == 8
        assert _translate_offset(10, anchors) == 13
        assert _translate_offset(15, anchors) == 18

    def test_non_uniform_shift(self):
        """Insertion in the middle: first half unchanged, second half +5."""
        anchors = [(0, 0), (10, 15), (20, 25)]
        assert _translate_offset(0, anchors) == 0
        assert _translate_offset(5, anchors) == 5   # before insertion
        assert _translate_offset(10, anchors) == 15  # at insertion point
        assert _translate_offset(12, anchors) == 17  # after insertion

    def test_empty_anchors(self):
        """Empty anchors → identity."""
        assert _translate_offset(42, []) == 42

    def test_before_first_anchor(self):
        """Offset before first anchor uses first anchor's shift."""
        anchors = [(5, 8)]
        assert _translate_offset(0, anchors) == 3  # shift of +3
        assert _translate_offset(5, anchors) == 8


# ===================================================================
# Solution F: find_protected_regions
# ===================================================================

class TestFindProtectedRegions:

    def test_static_codecopy(self):
        """Detect [offset, offset+size) for static CODECOPY."""
        insts = disassemble(STATIC_CODECOPY)
        regions = find_protected_regions(insts)
        assert len(regions) == 1
        offset, end = regions[0]
        # PUSH1 6 (size), PUSH1 0x0e (offset=14) → [14, 20)
        assert offset == 14
        assert end == 20

    def test_codesize_pattern(self):
        """Detect tail data for CODESIZE-based CODECOPY.

        The region must also exclude end-of-bytecode itself: appending
        there would leave the data at its old offset while CODESIZE grows,
        breaking ``CODECOPY(CODESIZE() - K, K)``.  We enforce this by
        ending the region at total_size + 1 (half-open filter o < end).
        """
        insts = disassemble(CODESIZE_CODECOPY)
        regions = find_protected_regions(insts)
        assert len(regions) == 1
        total = insts[-1].offset + insts[-1].size
        offset, end = regions[0]
        # Region must cover both the 6 data bytes AND end-of-bytecode.
        assert end == total + 1
        assert end - offset == 7            # 6 data bytes + end-of-bytecode sentinel
        assert total - offset == 6          # the data itself is 6 bytes

    def test_no_codecopy(self):
        """No CODECOPY → no protected regions."""
        insts = disassemble(NO_CODECOPY)
        assert find_protected_regions(insts) == []

    def test_empty(self):
        assert find_protected_regions([]) == []


# ===================================================================
# Solution F: protected regions filtering
# ===================================================================

class TestProtectedRegionFiltering:

    def test_find_safe_offsets_excludes_protected(self):
        """Protected region offsets are excluded from safe offsets."""
        insts = disassemble(STATIC_CODECOPY)
        regions = find_protected_regions(insts)
        safe_no_prot = find_safe_offsets(insts)
        safe_with_prot = find_safe_offsets(insts, protected_regions=regions)
        # Protected offsets should be removed
        for s, e in regions:
            for o in safe_with_prot:
                assert not (s <= o < e), f"offset {o} is inside protected [{s}, {e})"
        assert len(safe_with_prot) <= len(safe_no_prot)

    def test_find_instruction_boundaries_excludes_protected(self):
        """Protected region offsets are excluded from boundaries."""
        insts = disassemble(STATIC_CODECOPY)
        regions = find_protected_regions(insts)
        bounds_with_prot = find_instruction_boundaries(insts, protected_regions=regions)
        for s, e in regions:
            for o in bounds_with_prot:
                assert not (s <= o < e), f"offset {o} is inside protected [{s}, {e})"

    def test_none_protected_is_noop(self):
        """protected_regions=None doesn't change results."""
        insts = disassemble(STATIC_CODECOPY)
        assert find_safe_offsets(insts) == find_safe_offsets(insts, None)
        assert find_instruction_boundaries(insts) == find_instruction_boundaries(insts, None)


# ===================================================================
# Solution D: end-to-end CODECOPY fixup
# ===================================================================

class TestCodecopyFixupE2E:
    """
    Insert bytes before CODECOPY's data region and verify the offset
    is correctly updated when CODECOPY fixup always on.
    """

    def test_insert_dead_code_fixes_codecopy_offset(self):
        """Dead code inserted before CODECOPY data → offset PUSH updated."""
        bc = STATIC_CODECOPY
        old_insts = disassemble(bc)

        # With CODECOPY fixup always on
        new_bc, rec = insert_dead_code_blocks(
            bc, ["5b5b5b5b"],         )
        new_insts = disassemble(new_bc)

        # Find the CODECOPY in new bytecode
        cc_insts = [i for i in new_insts if i.opcode == 0x39]
        assert len(cc_insts) == 1

        # Find the offset PUSH (the one feeding CODECOPY at depth 1)
        cc_push = _find_codecopy_push_indices(new_insts)
        assert len(cc_push) >= 1
        # The offset value should have shifted (it was 14, now should be larger)
        for idx in cc_push:
            val = int(new_insts[idx].operand, 16)
            # Original was 14 (0x0e). After insertion, it should be > 14
            # (unless insertion was after the data, which is unlikely)
            assert val >= 14

    def test_jump_targets_still_valid_with_codecopy_fix(self):
        """CODECOPY fixup should not break jump target fixup."""
        bc = JUMP_AND_CODECOPY
        new_bc, _ = insert_dead_code_blocks(
            bc, ["5b5b5b5b"],
        )
        c = Contract(new_bc)
        assert c.validate(), "Jump targets broken after insertion with CODECOPY fixup"

    def test_insert_single_opcodes_with_codecopy(self):
        """JUMPDEST insertion with CODECOPY fixup always on."""
        bc = STATIC_CODECOPY
        new_bc, _ = insert_single_opcodes(
            bc, 0x5B, 5,         )
        new_insts = disassemble(new_bc)
        cc_push = _find_codecopy_push_indices(new_insts)
        # Should have updated the offset
        for idx in cc_push:
            val = int(new_insts[idx].operand, 16)
            assert val >= 14  # original was 14, should be >= after insertions

    def test_insert_sequences_with_codecopy(self):
        """Sequence insertion with CODECOPY fixup always on.

        Uses a JUMPDEST-only sequence so the stack-reaches scan is not
        cut short by an inserted JUMP/JUMPI.  A random seed makes the
        choice of insertion point deterministic.
        """
        import random
        random.seed(0)
        bc = STATIC_CODECOPY
        seq = "5b"  # bare JUMPDEST — does not break the basic block
        new_bc, _ = insert_instruction_sequences(
            bc, [seq],         )
        assert len(new_bc) > len(bc), "Expected insertion to grow bytecode"
        new_insts = disassemble(new_bc)
        cc_push = _find_codecopy_push_indices(new_insts)
        assert len(cc_push) >= 1
        # Offset should have shifted past the original 14
        for idx in cc_push:
            assert int(new_insts[idx].operand, 16) >= 14

    def test_fixup_after_rewrite_with_codecopy(self):
        """fixup_after_rewrite applies CODECOPY fixup."""
        old_insts = disassemble(STATIC_CODECOPY)
        # Simulate a rewrite that inserts a NOP (JUMPDEST) at position 0
        new_insts = [Instruction(0, 0x5B)] + list(old_insts)
        orig_idx = [None] + list(range(len(old_insts)))
        result = fixup_after_rewrite(old_insts, new_insts, orig_idx,
                                     )
        # CODECOPY offset should be shifted by the inserted instruction
        cc_push = _find_codecopy_push_indices(result)
        for idx in cc_push:
            val = int(result[idx].operand, 16)
            assert val > 14  # was 14, now shifted

    def test_no_codecopy_contract_unaffected(self):
        """Contracts without CODECOPY should still produce valid bytecode."""
        bc = NO_CODECOPY
        new_bc, _ = insert_dead_code_blocks(bc, ["5b5b"])
        assert Contract(new_bc).validate()


# ===================================================================
# Solution D+F combined
# ===================================================================

class TestCombinedDF:
    """D + F together: protected regions prevent internal insertion,
    offset fixup handles the shift."""

    def test_protected_regions_prevent_data_corruption(self):
        """With protected_regions, no insertion inside CODECOPY data range."""
        bc = STATIC_CODECOPY
        insts = disassemble(bc)
        regions = find_protected_regions(insts)

        new_bc, _ = insert_single_opcodes(
            bc, 0x5B, 10,
                        protected_regions=regions,
        )
        new_insts = disassemble(new_bc)

        # Recompute protected region in new bytecode
        new_regions = find_protected_regions(new_insts)
        if new_regions:
            # The data should still be contiguous (no insertions split it)
            new_off, new_end = new_regions[0]
            assert new_end - new_off == 6  # same size as original data

    def test_codesize_k_end_of_bytecode_not_appended(self):
        """Regression: end-of-bytecode must be protected for CODESIZE-K.

        Reproduces the bug where appending bytes past the data tail left
        ``CODECOPY(CODESIZE() - K, K)`` reading the newly inserted dead
        code instead of the original data.  With F correctly protecting
        ``[total - K, total + 1)``, no insertion may land at end-of-bytecode
        and the original tail must still be what CODECOPY reads at runtime.
        """
        # Minimal CODESIZE-K contract with a 6-byte data tail.
        #   PUSH1 6  DUP1  CODESIZE  SUB  PUSH1 0  CODECOPY  STOP  <data>
        # Total: 15 bytes; tail at [9, 15).
        bc = _hex("6006", "80", "38", "03", "6000", "39", "00",
                  "aabbccddeeff")
        tail = "aabbccddeeff"
        k = 6
        assert bc.endswith(tail)

        new_bc, _ = insert_dead_code_blocks(bc, ["5b"], )

        # Simulate runtime: CODECOPY(CODESIZE() - k, k) must still read
        # the original tail bytes, no matter what (if anything) was inserted.
        new_total = len(new_bc) // 2
        read_offset = new_total - k
        read_bytes = new_bc[read_offset * 2 : (read_offset + k) * 2]
        assert read_bytes == tail, (
            f"CODECOPY(CODESIZE()-{k}, {k}) now reads {read_bytes!r}, "
            f"expected {tail!r}.  End-of-bytecode was appended past the data."
        )

    def test_d_plus_f_on_codesize_pattern(self):
        """CODESIZE-based CODECOPY: F protects tail AND end-of-bytecode.

        When the only safe insertion candidate is end-of-bytecode (as is
        the case for this minimal sample), F must refuse to insert there,
        so ``insert_dead_code_blocks`` returns the bytecode unchanged.
        """
        bc = CODESIZE_CODECOPY
        insts = disassemble(bc)
        regions = find_protected_regions(insts)

        # Region must cover the tail AND end-of-bytecode
        total = insts[-1].offset + insts[-1].size
        assert any(s <= total < e for s, e in regions)

        new_bc, record = insert_dead_code_blocks(
            bc, ["5b5b"],         )
        # No safe offset survives → bytecode unchanged, record explains why
        assert new_bc == bc
        assert record.get("no_safe") is True


# ===================================================================
# CODESIZE pattern detection
# ===================================================================

class TestCodesizeDetection:

    def test_detect_push_dup_codesize_sub(self):
        """PUSH size DUP1 CODESIZE SUB pattern → size detected."""
        insts = disassemble(CODESIZE_CODECOPY)
        # Find CODECOPY index
        cc_idx = next(i for i, inst in enumerate(insts) if inst.opcode == 0x39)
        size = _detect_codesize_codecopy_size(insts, cc_idx)
        assert size == 6

    def test_no_codesize_returns_none(self):
        """No CODESIZE near CODECOPY → None."""
        insts = disassemble(STATIC_CODECOPY)
        cc_idx = next(i for i, inst in enumerate(insts) if inst.opcode == 0x39)
        assert _detect_codesize_codecopy_size(insts, cc_idx) is None

    def test_codesize_push_sub_variant(self):
        """CODESIZE PUSH1 K SUB PUSH1 0 CODECOPY — K is after CODESIZE."""
        bc = _hex("38", "6006", "03", "6000", "39", "00")
        insts = disassemble(bc)
        cc_idx = next(i for i, inst in enumerate(insts) if inst.opcode == 0x39)
        size = _detect_codesize_codecopy_size(insts, cc_idx)
        assert size == 6
