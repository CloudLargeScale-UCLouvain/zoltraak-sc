"""Invariant: a gate-REJECTED attempt must leave the working state untouched.

This is the check that catches chain poisoning, a defect ASR cannot see.

A loop of the form

    current = new_bc            # commit
    chain.record(cap, current)
    if not equivalent: continue # ...but the rejected candidate stays committed

lets one rejecting transform corrupt the tracker permanently: every subsequent
candidate is then rejected too, and the sample can spend zero queries. In a
run that looks like "the attack is slightly weaker": no error, no invalid
sample, plausible ASR. Only a state invariant exposes it.

The invariant is asserted at two levels:
  1. TrackedChain.trial_step must not mutate the chain, whatever the verdict.
  2. A full agent loop against a gate that rejects EVERYTHING must still make
     progress-free but state-preserving attempts, never degrading into a
     poisoned chain, and must keep querying once the gate accepts again.
"""
import pytest

from agents.chain_finalize import TrackedChain, capture_chain_step
from agents.random_agent import RandomAgent
from evm.disassembler import normalize_hex
from evm.validator import EVM_MAX_SIZE
from transforms.base import get_all_transforms

# A tiny, valid runtime bytecode with a JUMP/JUMPDEST so the tracker is exercised.
SAMPLE = normalize_hex(
    "6080604052348015600f57600080fd5b50603f80601d6000396000f3fe6080604052"
    "600080fdfea2646970667358221220"
)


def _first_applicable(bytecode):
    """Apply transforms until one produces a different bytecode; return (cap, new)."""
    for t in get_all_transforms():
        remaining = EVM_MAX_SIZE - len(bytecode) // 2
        if not t.is_feasible(remaining):
            continue
        try:
            with capture_chain_step() as cap:
                new_bc, _ = t.apply(bytecode, budget=remaining)
        except Exception:
            continue
        if new_bc != bytecode and len(new_bc) // 2 <= EVM_MAX_SIZE:
            return cap, new_bc
    pytest.skip("no applicable transform for the fixture bytecode")


def test_trial_step_never_mutates_the_chain():
    """trial_step must be side-effect free regardless of the gate verdict."""
    chain = TrackedChain(SAMPLE)
    before = chain.tracker
    cap, new_bc = _first_applicable(SAMPLE)

    trial, final, equivalent = chain.trial_step(cap, new_bc)

    # The chain is untouched: same tracker object, same original.
    assert chain.tracker is before, "trial_step mutated the chain's tracker"
    assert chain.original == SAMPLE
    # And the trial is a distinct object the caller may commit.
    assert trial is not before or before is None
    assert isinstance(equivalent, bool)
    assert isinstance(final, str)


def test_commit_only_advances_on_accept():
    """After an explicit commit the chain advances; without it, it does not."""
    chain = TrackedChain(SAMPLE)
    before = chain.tracker
    cap, new_bc = _first_applicable(SAMPLE)

    trial, _final, _equivalent = chain.trial_step(cap, new_bc)
    assert chain.tracker is before          # still not committed

    chain.commit(trial)
    assert chain.tracker is trial           # committed on demand


def test_rejected_attempt_leaves_agent_state_byte_identical():
    """The end-to-end invariant: with a gate that rejects every candidate, the
    agent's working bytecode must never drift, and it must spend no queries."""
    agent = RandomAgent(transforms=get_all_transforms())

    class NeverEvade:
        def predict(self, bc):
            return True, 0.99

        def predict_batch(self, bcs):
            return [(True, 0.99) for _ in bcs]

    # Force every gate verdict to False: no candidate may ever be committed.
    import agents.chain_finalize as cf

    original_trial = cf.TrackedChain.trial_step

    def always_reject(self, cap, new_hex):
        trial, final, _ = original_trial(self, cap, new_hex)
        return trial, final, False

    cf.TrackedChain.trial_step = always_reject
    try:
        result = agent.attack_sample(SAMPLE, NeverEvade(), max_steps=3)
    finally:
        cf.TrackedChain.trial_step = original_trial

    # Nothing was ever accepted: no queries spent, no transforms recorded, and
    # the emitted bytecode is still the original (state never drifted).
    assert result["queries_used"] == 0
    assert result["transforms_applied"] == []
    assert normalize_hex(result["final_bytecode"]) == SAMPLE
    assert result["evasive"] is False
