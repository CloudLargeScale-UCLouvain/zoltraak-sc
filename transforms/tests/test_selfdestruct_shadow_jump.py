"""
Test that SENSITIVE_DILUTION's shadow-skip jump stays valid when other transforms are applied after it.

Background
----------
SENSITIVE_DILUTION wraps each DELEGATECALL/SELFDESTRUCT with a dead shadow
block, guarded by a LIVE ``PUSH2 <skip>; JUMP`` that jumps over the shadow to a
trailing JUMPDEST. That jump is executed at runtime.

The transform fixes the jump locally, but never registered it with the
chain-level JumpTracker (unlike ``insert_dead_code_blocks``, which reports its
wrapper jump via ``_report_synthetic_jump``). Two things then compound under a
heavy expansion chain (observed only in ``ga_soft``, which dilutes to the
EIP-170 cap):

  1. LIVE_NOPS weaves NOPs *between* the shadow PUSH and its JUMP, so the
     per-transform fixup (which keys off ``PUSH`` adjacent to ``JUMP``) stops
     recognising it.
  2. PUSH_EXTEND / further insertion shifts the shadow JUMPDEST, so the stale
     PUSH operand points into the middle of an instruction.

Because the jump was never tracked, ``JumpTracker.finalize()`` cannot repair it
either. Result: an on-chain ``InvalidJump`` that the stateless equivalence
screen misses (it only probes empty / zero-arg calldata, which does not reach
the diluted call path). This produced the 59 ``invalid_jump`` replays in the
full-phishing1 gas/equivalence grid (all ``ga_soft``, 6 contracts).

The fix registers the shadow-skip jump with ``_report_synthetic_jump`` so
``finalize()`` re-resolves its operand from the shadow JUMPDEST's final offset.

These tests assert:
  * the shadow-skip jump is registered with the tracker (unit),
  * it survives a heavy expansion chain and lands on a JUMPDEST (end-to-end),
    with a control confirming the scenario genuinely reproduces the bug when the
    registration is disabled,
  * standalone SENSITIVE_DILUTION output is byte-identical to before the fix
    (the registration hook is a no-op outside a capture context).
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import evm.insertion as insertion
import transforms.sensitive_dilution as sd_mod
from evm.disassembler import disassemble, normalize_hex
from evm.insertion import capture_chain_step
from evm.opcodes import get_push_size
from evm.validator import EVM_MAX_SIZE, is_deployable
from transforms.sensitive_dilution import SensitiveDilutionTransform
from transforms.live_nops import LiveNopsTransform  # noqa: F401  (registers)
from transforms.code_rewrite import *  # noqa: F401,F403  (registers PUSH_EXTEND etc.)
from transforms.base import REGISTRY
from agents.chain_finalize import TrackedChain

# A real 276-byte DELEGATECALL proxy (phishing1 test_malicious, the "testmal_0060"
# contract that produced invalid_jump replays). Minimal and self-contained: the
# transform SEQUENCE below is hand-specified here, not replayed from a run dir.
PROXY_HEX = (
    "608060405236600a57005b600036606060008073475524de13f635cbbca065c3b70c3"
    "5cdeb6125ea6001600160a01b03168585604051603e92919060ce565b600060405180"
    "830381855af49150503d80600081146077576040519150601f19603f3d011682016040"
    "523d82523d6000602084013e607c565b606091505b50915091508160c15760405162461"
    "bcd60e51b815260206004820152600d60248201526c2b32b934b334b1b0ba34b7b71760"
    "991b604482015260640160405180910390fd5b8051945060200192505050f35b8183823"
    "76000910190815291905056fea264697066735822122064c0b8a05d2b382b15fdbd134f4"
    "51543a6e797ddda8055a298679b669e3e39a864736f6c634300080d0033"
)


def _shadow_skip_jumps(hex_code):
    """Every SENSITIVE_DILUTION shadow-skip jump: the first PUSH following a
    DELEGATECALL/SELFDESTRUCT. Returns list of (target, target_is_jumpdest)."""
    insts = disassemble(normalize_hex(hex_code))
    jd = {i.offset for i in insts if i.opcode == 0x5B}
    out = []
    for k, ins in enumerate(insts):
        if ins.opcode in (0xF4, 0xFF):  # DELEGATECALL / SELFDESTRUCT
            for j in range(k + 1, min(k + 4, len(insts))):
                if get_push_size(insts[j].opcode) > 0:
                    try:
                        t = int(insts[j].operand, 16) if insts[j].operand else 0
                    except ValueError:
                        t = -1
                    out.append((t, t in jd))
                    break
    return out


def _apply_chain(original, seq_names, seed=12345):
    """Apply a transform chain through the production TrackedChain finalize path
    (mirrors GAAgent._apply_sequence_final). Returns the finalized bytecode."""
    random.seed(seed)
    transforms = [REGISTRY[n]() for n in seq_names]
    current = original
    chain = TrackedChain(original)
    for t in transforms:
        remaining = EVM_MAX_SIZE - len(current) // 2
        if not t.is_feasible(remaining):
            continue
        with capture_chain_step() as cap:
            new_bc, _ = t.apply(current, budget=remaining)
        if len(new_bc) // 2 > EVM_MAX_SIZE or new_bc == current:
            continue
        current = new_bc
        chain.record(cap, current)
    final, _equiv = chain.finalize_equivalent(current)
    return final


# Heavy expansion: weave NOPs between the shadow PUSH and JUMP, then widen /
# shift the shadow JUMPDEST — the ga_soft dilution-to-cap pattern.
_EXPANSION_CHAIN = ["SENSITIVE_DILUTION"] + ["LIVE_NOPS", "PUSH_EXTEND"] * 30


def test_shadow_skip_jump_is_registered_with_tracker():
    """The unit-level defect: after SENSITIVE_DILUTION runs inside a capture
    context, the shadow-skip PUSH->JUMPDEST link must be reported so the tracker
    can maintain it. Pre-fix this list was empty."""
    with capture_chain_step() as cap:
        out, _ = SensitiveDilutionTransform().apply(PROXY_HEX)
    assert cap.synthetic, (
        "SENSITIVE_DILUTION reported no synthetic jump; the shadow-skip jump "
        "is invisible to JumpTracker and will desync under expansion."
    )
    # Each reported link must point a PUSH at a JUMPDEST in the emitted code.
    insts = disassemble(normalize_hex(out))
    for push_i, jd_i, _adj in cap.synthetic:
        assert insts[jd_i].opcode == 0x5B
        assert get_push_size(insts[push_i].opcode) > 0


def test_shadow_jump_survives_heavy_expansion():
    """End-to-end: after a heavy expansion chain, every shadow-skip jump lands on
    a JUMPDEST (no InvalidJump on-chain)."""
    final = _apply_chain(PROXY_HEX, _EXPANSION_CHAIN)
    shadows = _shadow_skip_jumps(final)
    assert shadows, "expected at least one shadow-skip jump in the diluted code"
    stale = [t for t, ok in shadows if not ok]
    assert not stale, f"shadow-skip jump targets not on a JUMPDEST: {[hex(t) for t in stale]}"


def test_expansion_chain_reproduces_bug_without_the_fix(monkeypatch):
    """Control: with the synthetic-jump registration disabled, the SAME chain
    leaves a stale shadow jump. This guards against the end-to-end test silently
    passing because the scenario stopped exercising the bug."""
    monkeypatch.setattr(insertion, "_report_synthetic_jump", lambda *a, **k: None)
    monkeypatch.setattr(sd_mod, "_report_synthetic_jump", lambda *a, **k: None)
    final = _apply_chain(PROXY_HEX, _EXPANSION_CHAIN)
    shadows = _shadow_skip_jumps(final)
    stale = [t for t, ok in shadows if not ok]
    assert stale, (
        "expected the un-registered shadow jump to desync under this chain; if "
        "this fails the end-to-end test is no longer a valid regression guard."
    )


def test_standalone_output_unchanged_by_fix(monkeypatch):
    """Outside a capture context the registration hook is a no-op, so standalone
    SENSITIVE_DILUTION output is byte-identical to pre-fix behaviour."""
    random.seed(7)
    out_fix, _ = SensitiveDilutionTransform().apply(PROXY_HEX)

    monkeypatch.setattr(sd_mod, "_report_synthetic_jump", lambda *a, **k: None)
    random.seed(7)
    out_nofix, _ = SensitiveDilutionTransform().apply(PROXY_HEX)

    assert out_fix == out_nofix
    ok, _ = is_deployable(out_fix)
    assert ok
