"""
Tests for the jump-target provenance tracker (evm.jump_tracker), which keeps
jump targets valid when several transforms are applied in a chain.

These exercise CHAINS of transforms, where one transform's insertions shift the
targets another transform has already fixed up.
"""
import random

import pytest

from agents.chain_finalize import TrackedChain, capture_chain_step
from evm.disassembler import disassemble, normalize_hex
from evm.jump_tracker import JumpTracker
from evm.mini_evm import execute, dispatcher_selectors, verify_equivalent
from evm.validator import EVM_MAX_SIZE
from transforms.base import get_transform


# A real, deploy-clean ERC-20-style runtime (7 selectors, nested internal calls /
# return addresses — the pattern that chained insertions can break). Verified to run
# without an invalid jump on every selector. Kept inline so the test is
# self-contained (no dataset dependency).
_SAMPLES = [
    "608060405234801561001057600080fd5b50600436106100625760003560e01c806306fdde03"
    "1461006757806318160ddd14610085578063313ce5671461009c57806370a08231146100bb57"
    "806395d89b41146100cf578063beabacc8146100d7575b600080fd5b61006f6100ec565b6040"
    "5161007c91906101d9565b60405180910390f35b61008e60035481565b6040519081526020016100"
    "7c565b6002546100a99060ff1681565b60405160ff909116815260200161007c565b61008e6100c9"
    "366004610243565b50600090565b61006f61017a565b6100ea6100e5366004610265565b61018756"
    "5b005b600080546100f9906102a1565b80601f0160208091040260200160405190810160405280929190"
    "818152602001828054610125906102a1565b80156101725780601f1061014757610100808354040283"
    "529160200191610172565b820191906000526020600020905b8154815290600101906020018083116101"
    "55578290036 01f168201915b505050505081565b600180546100f9906102a1565b816001600160a01b03"
    "16836001600160a01b03167fddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3"
    "ef836040516101cc91815260200190565b60405180910390a3505050565b600060208083528351808285015"
    "260005b81811015610206578581018301518582016040015282016101ea565b506000604082860101526040"
    "601f19601f8301168501019250505092915050565b80356001600160a01b038116811461023e57600080fd5b"
    "919050565b60006020828403121561025557600080fd5b61025e82610227565b9392505050565b6000806000"
    "6060848603121561027a57600080fd5b61028384610227565b925061029160208501610227565b9150604084"
    "013590509250925092565b600181811c908216806102b557607f821691505b6020821081036102d557634e487"
    "b7160e01b600052602260045260246000fd5b5091905056fea264697066735822122074ad0ef269114cf0785b"
    "9beeb22dc1532a03bfc8255303aeb785a977b110e93064736f6c63430008120033".replace(" ", ""),
]

_JD_INSERTERS = ["FAKE_BRANCH", "JUMPDEST_SCATTER", "SENSITIVE_DILUTION",
                 "SENSITIVE_GUARD", "PUSH_POP_PADDING", "ADD_REWRITE",
                 "JUMP_SPLIT"]


def _hits_invalid_jump(original_hex: str, candidate_hex: str) -> bool:
    """True if the candidate halts on an invalid jump for any dispatcher selector
    (the REACHABLE check — dead injected data never executes, so it is excluded)."""
    calldatas = [b""] + [s + b"\x00" * 32 for s in dispatcher_selectors(original_hex)]
    for cd in calldatas:
        r = execute(candidate_hex, cd)
        if r and r[0].startswith("INVALID_JUMP"):
            return True
    return False


def _run_chain(original_hex, chain, seed_base):
    """Apply a chain via the production TrackedChain; return (final, equivalent)."""
    cur = original_hex
    chain_obj = TrackedChain(original_hex)
    for si, name in enumerate(chain):
        random.seed(seed_base + 1000 * (si + 1))
        with capture_chain_step() as cap:
            new_bc, _ = get_transform(name).apply(cur, budget=EVM_MAX_SIZE - len(cur) // 2)
        if len(new_bc) // 2 > EVM_MAX_SIZE or new_bc == cur:
            continue
        cur = new_bc
        chain_obj.record(cap, cur)
    return chain_obj.finalize_equivalent(cur)


def test_capture_hooks_are_noop_without_context():
    # applying a transform with no active capture must not raise or change output
    bc = _SAMPLES[0]
    random.seed(1)
    out, _ = get_transform("FAKE_BRANCH").apply(bc)
    assert isinstance(out, str) and len(out) >= len(bc)


@pytest.mark.parametrize("chain_len", [2, 3, 4, 5, 6])
def test_emitted_samples_are_jumpvalid_and_equivalent(chain_len):
    """The production invariant: whenever the chain reports an equivalent sample,
    that sample has no reachable invalid jump AND is execution-equivalent to the
    original. (Non-equivalent chains are gated out by the agents and not asserted.)"""
    bc = _SAMPLES[0]
    checked = 0
    for trial in range(6):
        seed = 100 + 7 * chain_len + trial
        random.seed(seed)
        chain = [random.choice(_JD_INSERTERS) for _ in range(chain_len)]
        final, equivalent = _run_chain(bc, chain, seed_base=seed)
        if not equivalent:
            continue  # gated out in production; nothing to assert
        checked += 1
        assert not _hits_invalid_jump(bc, final), (
            f"equivalent sample still has a reachable invalid jump: {chain}")
        assert verify_equivalent(bc, final), (
            f"'equivalent' sample is not actually equivalent: {chain}")
    assert checked > 0, "no chain produced an equivalent sample to check"


def test_finalize_on_original_is_noop():
    # tracker with identity chain must not alter a clean original
    bc = normalize_hex(_SAMPLES[0])
    tr = JumpTracker(disassemble(bc))
    assert normalize_hex(tr.finalize(bc)) == bc
