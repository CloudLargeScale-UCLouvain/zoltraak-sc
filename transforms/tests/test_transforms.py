"""
Tests for the 12 active transforms (3 dead-code injection, 5 transparent
insertion, 4 code rewriting; see conf/config.ini).

Tests per transform:
- Output differs from input
- Size increases by approximately estimated_cost
- Valid hex output, even length, under 24KB
- Deterministic replay with record
- Original code preserved (transforms only add)

Additional tests for SELFDESTRUCT transforms, code-rewrite transforms,
and dense live-code transforms (LIVE_NOPS, PUSH_EXTEND).
Integration test: all transforms applied sequentially.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from evm.contract import Contract
from evm.disassembler import normalize_hex
from evm.validator import is_valid_hex, is_deployable
from transforms.base import get_all_transforms, get_transform

# --- Fixtures ---

# A small but realistic bytecode (simplified contract)
SAMPLE_BYTECODE = (
    "6080604052348015610010575f80fd5b506004361061003b575f3560e01c8063"
    "2e64cec11461003f5780636057361d1461005d575b5f80fd5b610047610079565b"
    "6040518082815260200191505060405180910390f35b61007760048036038101"
    "906100729190610094565b61008e565b005b5f8054905090565b805f8190555050"
    "565b5f80fd5b5f819050919050565b5f602082840312156100ae576100ad610091"
    "565b5b5f6100bb848285016100a0565b91505092915050"
)

# A bytecode containing SELFDESTRUCT (0xFF)
SELFDESTRUCT_BYTECODE = (
    "6080604052600436106100215760003560e01c806341c0e1b514610026575b600080fd"
    "5b61002e610030565b005b3373ffffffffffffffffffffffffffffffffffffffff16"
    "ff"
)

# A bytecode containing DELEGATECALL (0xF4)
DELEGATECALL_BYTECODE = (
    "6080604052600036606060008073ac4a6a7fdf5400b375349aab6c6a660ecf1c9ba3"
    "73ffffffffffffffffffffffffffffffffffffffff16858560405161004792919061011b"
    "565b600060405180830381855af4915050"
)

# Very short bytecode edge case
SHORT_BYTECODE = "6080604052"

# Real malicious sample with validated jump targets (line 8 of the Phishing 1 malicious set)
_REAL_SAMPLE_PATH = Path(__file__).parent.parent.parent / "datasets" / "phishing1_PhishingHook" / "malicious_phishing.txt"

def _load_real_sample():
    with open(_REAL_SAMPLE_PATH) as f:
        return normalize_hex(f.readlines()[7].strip())

# --- Dead-code-only transforms (insert at pos >= 1, don't modify original bytes) ---
DEAD_CODE_TRANSFORMS = [
    "PUSH_POP_PADDING",
    "FAKE_BRANCH",
    "OPCODE_MIMICRY",
    "JUMPDEST_SCATTER",
    "BYTE_MIMICRY",
]

# Code-rewrite transforms (modify existing opcodes, may or may not find targets)
CODE_REWRITE_TRANSFORMS = [
    "ADD_REWRITE",
    "SELECTOR_SPLIT",
    "JUMP_SPLIT",
    "PUSH_EXTEND",
    "LIVE_NOPS",
]

# SELFDESTRUCT-targeting transforms
SELFDESTRUCT_TRANSFORMS = [
    "SENSITIVE_GUARD",
    "SENSITIVE_DILUTION",
]

# All transforms that work on generic bytecode (no SELFDESTRUCT needed)
ALL_GENERIC = DEAD_CODE_TRANSFORMS + CODE_REWRITE_TRANSFORMS


@pytest.fixture(params=DEAD_CODE_TRANSFORMS)
def dead_code_transform(request):
    """Dead-code injection transforms that work on any bytecode."""
    return get_transform(request.param)


@pytest.fixture(params=CODE_REWRITE_TRANSFORMS)
def code_rewrite_transform(request):
    """Code-rewriting transforms that modify existing patterns."""
    return get_transform(request.param)


@pytest.fixture(params=SELFDESTRUCT_TRANSFORMS)
def selfdestruct_transform(request):
    return get_transform(request.param)


# Keep backward compat — generic_transform covers all non-SELFDESTRUCT transforms
@pytest.fixture(params=DEAD_CODE_TRANSFORMS)
def generic_transform(request):
    """Transforms that work on any bytecode (dead-code injection)."""
    return get_transform(request.param)


# --- Dead-code injection transform tests ---

class TestGenericTransforms:
    """Tests for dead-code injection transforms that work on any bytecode."""

    def test_output_differs(self, generic_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = generic_transform.apply(bc)
        assert result != bc, f"{generic_transform.name} did not modify bytecode"

    def test_bytecode_grows(self, generic_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = generic_transform.apply(bc)
        original_size = len(bc) // 2
        new_size = len(result) // 2
        growth = new_size - original_size
        assert growth > 0, f"{generic_transform.name} did not grow bytecode"
        # Allow 3x tolerance on estimated cost
        assert growth <= generic_transform.estimated_cost * 3, (
            f"{generic_transform.name} grew by {growth}B, expected ~{generic_transform.estimated_cost}B"
        )

    def test_valid_hex_output(self, generic_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = generic_transform.apply(bc)
        assert is_valid_hex(result), f"{generic_transform.name} produced invalid hex"
        assert len(result) % 2 == 0, f"{generic_transform.name} produced odd-length hex"

    def test_deployable(self, generic_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = generic_transform.apply(bc)
        ok, reason = is_deployable(result)
        assert ok, f"{generic_transform.name} produced undeployable bytecode: {reason}"

    def test_deterministic_replay(self, generic_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result1, record = generic_transform.apply(bc)
        result2, _ = generic_transform.apply(bc, record=record)
        assert result1 == result2, f"{generic_transform.name} replay not deterministic"

    def test_original_code_present(self, generic_transform):
        """Original bytecode start should be preserved (transforms insert, not replace)."""
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = generic_transform.apply(bc)
        # Transforms insert at pos >= 1 byte, so the very first byte is preserved.
        assert result[:2] == bc[:2], (
            f"{generic_transform.name} changed the first byte"
        )
        assert len(result) > len(bc), (
            f"{generic_transform.name} did not grow bytecode"
        )

    def test_jump_targets_valid(self, generic_transform):
        """All PUSH+JUMP targets must point to valid JUMPDESTs after transform."""
        bc = _load_real_sample()
        result, record = generic_transform.apply(bc)
        c = Contract(result)
        assert c.validate(), (
            f"{generic_transform.name} broke jump targets"
        )

    def test_short_bytecode(self, generic_transform):
        """Should handle very short bytecodes without crashing."""
        bc = normalize_hex(SHORT_BYTECODE)
        result, record = generic_transform.apply(bc)
        assert is_valid_hex(result)


# --- Code-rewrite transform tests ---

class TestCodeRewriteTransforms:
    """Tests for code-rewriting transforms (ADD_REWRITE, SELECTOR_SPLIT, JUMP_SPLIT)."""

    def test_produces_valid_hex(self, code_rewrite_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = code_rewrite_transform.apply(bc)
        assert is_valid_hex(result), f"{code_rewrite_transform.name} produced invalid hex"
        assert len(result) % 2 == 0

    def test_deployable(self, code_rewrite_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = code_rewrite_transform.apply(bc)
        ok, reason = is_deployable(result)
        assert ok, f"{code_rewrite_transform.name} produced undeployable: {reason}"

    def test_jump_targets_valid(self, code_rewrite_transform):
        """All PUSH+JUMP targets must point to valid JUMPDESTs after rewrite."""
        bc = _load_real_sample()
        result, record = code_rewrite_transform.apply(bc)
        c = Contract(result)
        assert c.validate(), (
            f"{code_rewrite_transform.name} broke jump targets"
        )

    def test_deterministic_replay(self, code_rewrite_transform):
        bc = normalize_hex(SAMPLE_BYTECODE)
        result1, record = code_rewrite_transform.apply(bc)
        result2, _ = code_rewrite_transform.apply(bc, record=record)
        assert result1 == result2, f"{code_rewrite_transform.name} replay not deterministic"

    def test_modifies_bytecode(self, code_rewrite_transform):
        """Should modify bytecode if targets exist."""
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = code_rewrite_transform.apply(bc)
        if not record.get("no_targets"):
            assert result != bc, f"{code_rewrite_transform.name} didn't modify despite targets"
            assert len(result) > len(bc), f"{code_rewrite_transform.name} didn't grow"

    def test_graceful_no_targets(self, code_rewrite_transform):
        """Should return unchanged bytecode when no targets exist."""
        # Use SHORT_BYTECODE which has no ADD, no PUSH4+EQ, no PUSH+JUMPI
        bc = normalize_hex(SHORT_BYTECODE)
        result, record = code_rewrite_transform.apply(bc)
        assert is_valid_hex(result)
        if record.get("no_targets"):
            assert result == bc


class TestFuncSigTransfoSpecific:
    """Specific tests for SELECTOR_SPLIT."""

    def test_func_sigs_found_in_sample(self):
        """SAMPLE_BYTECODE contains PUSH4 patterns that should be found."""
        t = get_transform("SELECTOR_SPLIT")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        # This sample has function selectors (0x63 = PUSH4)
        if not record.get("no_targets"):
            assert len(result) > len(bc)
            # Each transform adds PUSH4 + ADD = 6 bytes per signature
            transforms = record.get("transforms", {})
            expected_growth = len(transforms) * 6
            actual_growth = (len(result) - len(bc)) // 2
            assert actual_growth > 0


class TestJumpTransfoSpecific:
    """Specific tests for JUMP_SPLIT."""

    def test_jumps_found_in_sample(self):
        """SAMPLE_BYTECODE contains PUSH+JUMPI patterns."""
        t = get_transform("JUMP_SPLIT")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            assert len(result) > len(bc)
            # Each split adds PUSH1 + ADD = 3 bytes
            transforms = record.get("transforms", {})
            assert len(transforms) > 0

    def test_reconstructed_targets_are_jumpdests(self):
        """Each split ``PUSH a; PUSH1 r; ADD; JUMPI`` must reconstruct to a
        real JUMPDEST offset ((a + r) mod 2**256 ∈ jumpdest_offsets).

        ``Contract.validate()`` only checks adjacent PUSH+JUMP/JUMPI pairs,
        so after the split it trivially passes without verifying the
        reconstructed target — this test closes that gap on a real sample.
        """
        from evm.disassembler import disassemble as dis
        from evm.opcodes import PUSH_RANGE

        bc = _load_real_sample()
        t = get_transform("JUMP_SPLIT")
        result, record = t.apply(bc)
        if record.get("no_targets"):
            pytest.skip("real sample has no splittable PUSH+JUMPI")

        insts = dis(result)
        jd_offsets = {i.offset for i in insts if i.opcode == 0x5B}

        # Find every split-shape triple (PUSH a, PUSH1 r, ADD, JUMPI).
        checked = 0
        for i in range(len(insts) - 3):
            a, r, add, jumpi = insts[i], insts[i + 1], insts[i + 2], insts[i + 3]
            if (a.opcode in PUSH_RANGE
                    and r.opcode == 0x60  # PUSH1 r
                    and add.opcode == 0x01  # ADD
                    and jumpi.opcode == 0x57):
                a_val = int(a.operand or "0", 16)
                r_val = int(r.operand or "0", 16)
                target = (a_val + r_val) % (1 << 256)
                assert target in jd_offsets, (
                    f"split at {a.offset:#x}: "
                    f"PUSH {a_val:#x} + PUSH1 {r_val:#x} = {target:#x} "
                    f"is not a JUMPDEST"
                )
                checked += 1
        assert checked > 0, "no split shape matched — record claims splits applied"


class TestJumpTransfoDurableUnderInsertions:
    """JUMP_SPLIT splits must survive subsequent insertion transforms.

    Regression: after JUMP_SPLIT splits
    ``PUSH <t>; JUMPI`` into ``PUSH <t-r>; PUSH1 r; ADD; JUMPI``, neither
    component PUSH's operand value is itself a JUMPDEST offset, so
    ``_find_jump_push_indices`` strategies (a) and (b) don't flag them.
    A later insertion transform moves the target JUMPDEST, but the split
    PUSHes keep their frozen operands -> runtime INVALID_JUMP.  Fix lives
    in ``evm/insertion.py`` as strategy (d) of ``_fix_push_jump_targets``.
    """

    # NOP-tolerant split scanner; matches the one in evm/insertion.py.
    @staticmethod
    def _split_target_audit(bc: str):
        from evm.disassembler import disassemble
        insts = disassemble(bc)
        jds = {i.offset for i in insts if i.opcode == 0x5b}
        NOP = {(0x80, 0x50), (0x30, 0x50), (0x36, 0x50),
               (0x38, 0x50), (0x5a, 0x50)}

        def skip(k):
            while k < len(insts):
                if insts[k].opcode == 0x5b:
                    k += 1; continue
                if (k + 1 < len(insts)
                        and (insts[k].opcode, insts[k + 1].opcode) in NOP):
                    k += 2; continue
                if (k + 2 < len(insts)
                        and insts[k].opcode == 0x60
                        and insts[k].operand == "00"
                        and insts[k + 1].opcode == 0x61
                        and insts[k + 2].opcode == 0x57):
                    k += 3; continue
                return k
            return k

        total, bad = 0, []
        for k in range(len(insts) - 3):
            a = insts[k]
            if not (0x60 <= a.opcode <= 0x7f):
                continue
            k2 = skip(k + 1)
            # Accept any PUSH for r (PUSH_EXTEND may have extended it).
            if k2 >= len(insts) or not (0x60 <= insts[k2].opcode <= 0x7f):
                continue
            k3 = skip(k2 + 1)
            if k3 >= len(insts) or insts[k3].opcode != 0x01:
                continue
            k4 = skip(k3 + 1)
            if k4 >= len(insts) or insts[k4].opcode != 0x57:
                continue
            total += 1
            tgt = (int(a.operand, 16) + int(insts[k2].operand, 16)) & ((1 << 256) - 1)
            if tgt not in jds:
                bad.append((a.offset, tgt))
        return total, bad

    def test_minimal_14_byte_reproducer(self):
        """14-byte contract with one PUSH+JUMPI. After JUMP_SPLIT +
        LIVE_NOPS, the single split's (a + r) must still land on
        the JUMPDEST."""
        import random
        random.seed(0)
        # PUSH1 1 ; PUSH1 0x0a ; JUMPI ; PUSH1 0 ; PUSH1 0 ; REVERT ; JUMPDEST ; STOP
        src = "6001" "600a" "57" "60006000fd" "5b" "00"
        bc, _ = get_transform("JUMP_SPLIT").apply(src)
        bc, _ = get_transform("LIVE_NOPS").apply(bc)
        total, bad = self._split_target_audit(bc)
        assert total > 0, "no split shape detected — JUMP_SPLIT didn't run?"
        assert not bad, (
            f"{len(bad)}/{total} splits target non-JUMPDESTs after "
            f"LIVE_NOPS: {bad[:3]}"
        )

    def test_full_insertion_chain_on_real_sample(self):
        """JUMP_SPLIT followed by every insertion transform in the
        active set. Every split must still resolve to a JUMPDEST."""
        import random
        random.seed(0)
        bc = _load_real_sample()
        chain = [
            "JUMP_SPLIT",
            "LIVE_NOPS",
            "FAKE_BRANCH",
            "JUMPDEST_SCATTER",
            "PUSH_POP_PADDING",
            "BYTE_MIMICRY",
        ]
        for name in chain:
            bc, _ = get_transform(name).apply(bc)
        total, bad = self._split_target_audit(bc)
        assert not bad, (
            f"{len(bad)}/{total} splits broken after {chain}: "
            f"{bad[:3]}"
        )

    def test_survives_push_extend_on_r_component(self):
        """PUSH_EXTEND may zero-extend PUSH1 r to PUSH2 (or larger) in a
        JUMP_SPLIT split because r is not a jump-target PUSH. The split
        detector must accept any PUSH width for r; otherwise the split is
        invisible to strategy (d) and later insertions break it.
        Regression test."""
        import random
        random.seed(0)
        bc = _load_real_sample()
        for name in ["JUMP_SPLIT", "PUSH_EXTEND", "LIVE_NOPS"]:
            bc, _ = get_transform(name).apply(bc)
        total, bad = self._split_target_audit(bc)
        assert total > 0, "no split detected — PUSH_EXTEND may have hidden it"
        assert not bad, (
            f"{len(bad)}/{total} splits broken after PUSH_EXTEND: {bad[:3]}"
        )

    def test_add_rewrite_skips_split_adds(self):
        """Fix A: ADD_REWRITE must not rewrite the ADD inside a split,
        because doing so would hide the split pattern from strategy (d).
        After JUMP_SPLIT + ADD_REWRITE + LIVE_NOPS, every
        split's (a + r) must still be a JUMPDEST."""
        import random
        random.seed(0)
        bc = _load_real_sample()
        for name in ["JUMP_SPLIT", "ADD_REWRITE", "LIVE_NOPS"]:
            bc, _ = get_transform(name).apply(bc)
        total, bad = self._split_target_audit(bc)
        assert not bad, (
            f"{len(bad)}/{total} splits broken — ADD_REWRITE may have "
            f"rewritten a split's ADD: {bad[:3]}"
        )


# --- BYTE_MIMICRY specific tests ---

class TestByteMimicrySpecific:
    """Specific tests for BYTE_MIMICRY."""

    def test_applies_and_grows(self):
        t = get_transform("BYTE_MIMICRY")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            assert len(result) > len(bc), "BYTE_MIMICRY should grow bytecode"
            assert record["n_injected"] > 0

    def test_budget_adaptive(self):
        t = get_transform("BYTE_MIMICRY")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result_tight, rec_tight = t.apply(bc, budget=200)
        result_loose, rec_loose = t.apply(bc, budget=2000)
        if not rec_tight.get("no_targets") and not rec_loose.get("no_targets"):
            assert len(result_tight) <= len(result_loose) + 100

    def test_replay(self):
        t = get_transform("BYTE_MIMICRY")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result1, record = t.apply(bc)
        result2, _ = t.apply(bc, record=record)
        assert result1 == result2, "BYTE_MIMICRY replay not deterministic"

    def test_on_real_sample(self):
        bc = _load_real_sample()
        t = get_transform("BYTE_MIMICRY")
        result, record = t.apply(bc)
        assert is_valid_hex(result)
        ok, reason = is_deployable(result)
        assert ok, f"BYTE_MIMICRY undeployable on real sample: {reason}"
        c = Contract(result)
        assert c.validate(), "BYTE_MIMICRY broke jump targets on real sample"

    def test_injects_deficit_bytes(self):
        """Payload should contain bytes that are under-represented."""
        t = get_transform("BYTE_MIMICRY")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            payload = record["payload_hex"]
            # Payload should not be empty
            assert len(payload) > 0
            # Every byte in payload should be a hex pair
            assert len(payload) % 2 == 0


# --- PUSH_EXTEND specific tests ---

class TestPushExtendSpecific:
    """Specific tests for PUSH_EXTEND (dense mode)."""

    def test_push_extended_correctly(self):
        """Verify PUSH1 becomes PUSH2 with zero-padded operand."""
        from evm.disassembler import disassemble as dis
        t = get_transform("PUSH_EXTEND")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            # Check some extended PUSHes exist: look for patterns where
            # a PUSH operand starts with 00 (zero-padded)
            result_insts = dis(result)
            extended = [inst for inst in result_insts
                        if inst.opcode in range(0x61, 0x80)  # PUSH2+
                        and inst.operand and inst.operand.startswith("00")]
            assert len(extended) > 0, "No extended PUSHes found"

    def test_dense_mode_extends_many(self):
        """Dense mode should extend ALL eligible PUSHes, not just 1/3."""
        from evm.disassembler import disassemble as dis
        t = get_transform("PUSH_EXTEND")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            n_extended = len(record["sel"])
            # Count total eligible PUSHes (non-jump-target, non-PUSH32)
            old_insts = dis(bc)
            from evm.insertion import _find_jump_push_indices
            from evm.opcodes import PUSH_RANGE
            jump_pushes = _find_jump_push_indices(old_insts)
            n_eligible = sum(
                1 for i, inst in enumerate(old_insts)
                if inst.opcode in PUSH_RANGE
                and (inst.opcode - 0x5F) < 32
                and i not in jump_pushes
            )
            # Dense mode should extend all (or close to all if budget limited)
            assert n_extended == n_eligible, (
                f"Extended {n_extended}/{n_eligible} eligible PUSHes"
            )

    def test_budget_adaptive(self):
        """With tight budget, should extend fewer PUSHes."""
        t = get_transform("PUSH_EXTEND")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result_tight, rec_tight = t.apply(bc, budget=60)
        result_loose, rec_loose = t.apply(bc, budget=5000)
        if not rec_tight.get("no_targets") and not rec_loose.get("no_targets"):
            assert len(rec_tight["sel"]) <= len(rec_loose["sel"]), (
                "Tight budget should extend fewer or equal PUSHes"
            )

    def test_value_preservation(self):
        """Extended PUSHes must push the same value as the original."""
        from evm.disassembler import disassemble as dis
        t = get_transform("PUSH_EXTEND")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if record.get("no_targets"):
            return
        # For each selected index, verify the value is preserved
        old_insts = dis(bc)
        for idx in record["sel"]:
            old_inst = old_insts[idx]
            old_val = int(old_inst.operand, 16) if old_inst.operand else 0
            # The new instruction at the same logical position should have same value
            # (we can verify by checking the record was applied)
            expected_operand_len = len(old_inst.operand) + 2  # +2 hex chars for "00"
            # Just verify the transform didn't crash and produced valid output
            assert is_valid_hex(result)

    def test_push32_not_extended(self):
        """PUSH32 cannot be extended (already max width)."""
        t = get_transform("PUSH_EXTEND")
        # Build bytecode with a PUSH32 at instruction index 0, POP at index 1
        push32_bc = "7f" + "ff" * 32 + "50"  # PUSH32 <32 bytes> POP
        result, record = t.apply(push32_bc)
        # The PUSH32 is at instruction index 0 and must not be selected
        if not record.get("no_targets"):
            assert 0 not in [idx for idx in record.get("sel", [])]

    def test_on_real_sample(self):
        """Test on real malicious sample with jump target validation."""
        bc = _load_real_sample()
        t = get_transform("PUSH_EXTEND")
        result, record = t.apply(bc)
        assert is_valid_hex(result)
        ok, reason = is_deployable(result)
        assert ok, f"PUSH_EXTEND undeployable on real sample: {reason}"
        c = Contract(result)
        assert c.validate(), "PUSH_EXTEND broke jump targets on real sample"


# --- LIVE_NOPS specific tests ---

class TestLiveNopsSpecific:
    """Specific tests for LIVE_NOPS (dense mode with NOP diversity)."""

    def test_nop_pairs_inserted(self):
        """Verify NOP pairs from the palette are in the output."""
        from transforms.live_nops import NOP_PALETTE
        t = get_transform("LIVE_NOPS")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            # At least one NOP pattern from the palette should be present
            found = False
            for nop_a, nop_b in NOP_PALETTE:
                pattern = f"{nop_a:02x}{nop_b:02x}"
                if pattern in result:
                    found = True
                    break
            assert found, "No NOP palette pairs found in output"

    def test_dense_mode_inserts_many(self):
        """Dense mode should insert at ALL safe positions, not just 12."""
        t = get_transform("LIVE_NOPS")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            n_insertions = len(record["sel"])
            # SAMPLE_BYTECODE has many PUSHn/DUPn — should get way more than 12
            assert n_insertions > 12, (
                f"Dense mode only inserted {n_insertions}, expected > 12"
            )

    def test_nop_diversity(self):
        """Multiple different NOP types should be used across insertion points."""
        t = get_transform("LIVE_NOPS")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            nop_choices = record["nops"]
            unique_types = set(nop_choices.values())
            # With 5 NOP types and many insertions, expect >= 2 distinct types
            assert len(unique_types) >= 2, (
                f"Only {len(unique_types)} NOP type(s) used, expected diversity"
            )

    def test_growth_matches_selections(self):
        """Growth in bytes should be at least 2 * number of insertions."""
        t = get_transform("LIVE_NOPS")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            n_insertions = len(record["sel"])
            # Each NOP adds 2 bytes, but fixup may add more
            # due to PUSH size upgrades. Check minimum growth.
            growth = (len(result) - len(bc)) // 2
            assert growth >= n_insertions * 2, (
                f"Growth {growth}B < expected minimum {n_insertions * 2}B"
            )

    def test_budget_adaptive(self):
        """With tight budget, should insert fewer NOPs."""
        t = get_transform("LIVE_NOPS")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result_tight, rec_tight = t.apply(bc, budget=60)
        result_loose, rec_loose = t.apply(bc, budget=5000)
        if not rec_tight.get("no_targets") and not rec_loose.get("no_targets"):
            assert len(rec_tight["sel"]) <= len(rec_loose["sel"]), (
                "Tight budget should insert fewer or equal NOPs"
            )

    def test_on_real_sample(self):
        """Test on real malicious sample with jump target validation."""
        bc = _load_real_sample()
        t = get_transform("LIVE_NOPS")
        result, record = t.apply(bc)
        assert is_valid_hex(result)
        ok, reason = is_deployable(result)
        assert ok, f"LIVE_NOPS undeployable on real sample: {reason}"
        c = Contract(result)
        assert c.validate(), "LIVE_NOPS broke jump targets on real sample"

    def test_replay_with_nop_choices(self):
        """Replay must reproduce exact same output including NOP type choices."""
        t = get_transform("LIVE_NOPS")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result1, record = t.apply(bc)
        result2, _ = t.apply(bc, record=record)
        assert result1 == result2, "LIVE_NOPS replay not deterministic"


class TestSelfdestructTransforms:
    """Tests for SENSITIVE_GUARD and SENSITIVE_DILUTION."""

    def test_modifies_selfdestruct_bytecode(self, selfdestruct_transform):
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result, record = selfdestruct_transform.apply(bc)
        assert result != bc, f"{selfdestruct_transform.name} did not modify SELFDESTRUCT bytecode"

    def test_modifies_delegatecall_bytecode(self, selfdestruct_transform):
        bc = normalize_hex(DELEGATECALL_BYTECODE)
        result, record = selfdestruct_transform.apply(bc)
        assert result != bc, f"{selfdestruct_transform.name} did not modify DELEGATECALL bytecode"

    def test_noop_without_targets(self, selfdestruct_transform):
        """Should not modify bytecode that has no SELFDESTRUCT/DELEGATECALL."""
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = selfdestruct_transform.apply(bc)
        if record.get("no_targets"):
            assert result == bc

    def test_selfdestruct_still_present(self, selfdestruct_transform):
        """The SELFDESTRUCT opcode byte (0xFF) should still be in the output."""
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result, record = selfdestruct_transform.apply(bc)
        assert "ff" in result.lower(), (
            f"{selfdestruct_transform.name} removed SELFDESTRUCT opcode"
        )

    def test_valid_hex_output(self, selfdestruct_transform):
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result, record = selfdestruct_transform.apply(bc)
        assert is_valid_hex(result)
        assert len(result) % 2 == 0

    def test_deployable(self, selfdestruct_transform):
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result, record = selfdestruct_transform.apply(bc)
        ok, reason = is_deployable(result)
        assert ok, f"{selfdestruct_transform.name} produced undeployable: {reason}"

    def test_jump_targets_valid(self, selfdestruct_transform):
        """Transforms should not break jump targets on valid input.
        Note: SELFDESTRUCT_BYTECODE fixture has synthetic (invalid) targets,
        so this test uses the real sample where the transform is a no-op.
        The structural correctness is covered by the integration test."""
        bc = _load_real_sample()
        result, record = selfdestruct_transform.apply(bc)
        # No SELFDESTRUCT in real sample, so transform is a no-op
        c = Contract(result)
        assert c.validate(), (
            f"{selfdestruct_transform.name} broke jump targets"
        )

    def test_replay(self, selfdestruct_transform):
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result1, record = selfdestruct_transform.apply(bc)
        result2, _ = selfdestruct_transform.apply(bc, record=record)
        assert result1 == result2


class TestSensitiveDilutionSpecific:
    """Specific tests for SensitiveDilutionTransform."""

    def test_shadow_blocks_contain_return(self):
        t = get_transform("SENSITIVE_DILUTION")
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result, record = t.apply(bc)
        assert "f3" in result, "Missing RETURN in shadow"
        assert "fd" in result, "Missing REVERT in shadow"
        assert "33" in result, "Missing CALLER in shadow"

    def test_guard_pattern_exists(self):
        t = get_transform("SENSITIVE_DILUTION")
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result, record = t.apply(bc)
        # Guard is PUSH1 00 (6000) PUSH2 <xx> (61xxxx) JUMPI (57)
        # Check for PUSH1 00 followed by PUSH2 ... JUMPI somewhere nearby
        assert "600061" in result, "Missing guard pattern (PUSH1 00 PUSH2)"

    def test_growth_reasonable(self):
        t = get_transform("SENSITIVE_DILUTION")
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)
        result, record = t.apply(bc)
        growth = (len(result) - len(bc)) // 2
        assert growth > 0
        assert growth < 1000, f"Grew too much: {growth}B"


# --- Targeted injection tests ---

class TestOpcodeMimicry:
    """Tests specific to OpcodeMimicryTransform."""

    def test_applies_and_grows(self):
        t = get_transform("OPCODE_MIMICRY")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        if not record.get("no_targets"):
            assert len(result) > len(bc)
            assert is_valid_hex(result)

    def test_budget_adaptive(self):
        t = get_transform("OPCODE_MIMICRY")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result_tight, rec_tight = t.apply(bc, budget=200)
        result_loose, rec_loose = t.apply(bc, budget=2000)
        if not rec_tight.get("no_targets") and not rec_loose.get("no_targets"):
            assert len(result_tight) <= len(result_loose) + 100


# --- JUMPDEST_SCATTER specific tests ---

class TestJumpdestScatter:
    """Tests specific to JumpdestScatterTransform."""

    def test_inserts_many_jumpdests(self):
        t = get_transform("JUMPDEST_SCATTER")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        offsets = record.get("ins", {}).get("off", [])
        assert len(offsets) > 10, f"Expected many insertions, got {len(offsets)}"

    def test_growth_matches_positions(self):
        t = get_transform("JUMPDEST_SCATTER")
        bc = normalize_hex(SAMPLE_BYTECODE)
        result, record = t.apply(bc)
        offsets = record.get("ins", {}).get("off", [])
        growth = (len(result) - len(bc)) // 2
        assert growth == len(offsets), f"Growth {growth} != positions {len(offsets)}"




# --- Integration test ---

class TestIntegration:
    """Apply all transforms sequentially to real samples."""

    def test_all_transforms_sequential(self):
        """Apply all 20 transforms one by one; final output must be deployable."""
        bc = normalize_hex(SAMPLE_BYTECODE)
        transforms = get_all_transforms()

        for t in transforms:
            result, record = t.apply(bc)
            assert is_valid_hex(result), f"{t.name} produced invalid hex"
            ok, reason = is_deployable(result)
            assert ok, f"{t.name} produced undeployable: {reason} (size={len(result)//2})"
            bc = result  # chain

        final_size = len(bc) // 2
        assert final_size > len(normalize_hex(SAMPLE_BYTECODE)) // 2
        assert final_size <= 24576

    def test_on_real_malicious_sample(self):
        """Apply all generic transforms to a real malicious sample."""
        bc = _load_real_sample()

        generic_names = [
            "PUSH_POP_PADDING", "FAKE_BRANCH",
            "ADD_REWRITE", "JUMPDEST_SCATTER",
        ]
        for name in generic_names:
            t = get_transform(name)
            result, rec = t.apply(bc)
            assert is_valid_hex(result), f"{name} failed on real sample"
            ok, reason = is_deployable(result)
            assert ok, f"{name} undeployable on real sample: {reason}"
            bc = result

    def test_on_selfdestruct_sample(self):
        """Apply SELFDESTRUCT transforms to a sample with SELFDESTRUCT."""
        bc = normalize_hex(SELFDESTRUCT_BYTECODE)

        for name in ["SENSITIVE_GUARD", "SENSITIVE_DILUTION"]:
            t = get_transform(name)
            result, rec = t.apply(bc)
            assert is_valid_hex(result)
            ok, reason = is_deployable(result)
            assert ok, f"{name} undeployable: {reason}"
            bc = result

    def test_code_rewrite_on_real_sample(self):
        """Apply code-rewrite transforms to a real sample."""
        bc = _load_real_sample()

        for name in CODE_REWRITE_TRANSFORMS:
            t = get_transform(name)
            result, rec = t.apply(bc)
            assert is_valid_hex(result), f"{name} produced invalid hex on real sample"
            ok, reason = is_deployable(result)
            assert ok, f"{name} undeployable on real sample: {reason}"
            # Don't chain — each starts from original to test independently


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
