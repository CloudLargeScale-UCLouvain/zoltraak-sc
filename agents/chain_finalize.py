"""
Shared jump-tracking finalize for the attack agents.

Every agent applies a chain of transforms whose per-transform address fixup is
unreliable under composition (see evm.jump_tracker). These helpers thread a
JumpTracker through the applied chain and produce a final bytecode whose jump
targets are globally correct, then gate it on an execution-equivalence check so
that only samples that provably preserve behaviour are reported as evasive.

Design goals:
  * Sound: the finalized sample is execution-verified equivalent to the original,
    or it is not counted as an evasion.
  * Non-invasive: agents keep exploring on the per-transform-fixed bytecode; the
    tracker only rewrites jump-target operands at the end.
  * Fail-safe: any tracking failure falls back to the plain bytecode + the same
    equivalence gate.
"""
from typing import Optional, Tuple

from evm.insertion import capture_chain_step
from evm.jump_tracker import new_tracker, step_tracker, finalize_tracker
from evm.mini_evm import verify_equivalent
from evm.validator import EVM_MAX_SIZE

__all__ = ["capture_chain_step", "TrackedChain"]


class TrackedChain:
    """Threads a JumpTracker through a live transform chain for one sample."""

    def __init__(self, original_hex: str):
        self.original = original_hex
        self.tracker = new_tracker(original_hex)

    @property
    def tracker_active(self) -> bool:
        """True iff the tracker has NOT fallen back (via _UntrackedStructureChange)
        for this sample. When False, finalize() returns the per-transform-fixed
        bytecode, whose jump targets may be broken by chained insertions — so a rejection while
        tracker_active is False is attributable to the tracker giving up (a
        recoverable loss), not to a genuine semantic divergence."""
        return self.tracker is not None

    def record(self, cap, new_hex: str) -> None:
        """Advance the tracker across one ACCEPTED transform application."""
        self.tracker = step_tracker(self.tracker, cap, new_hex)

    def trial_step(self, cap, new_hex: str):
        """Gate a candidate WITHOUT mutating this chain (deferred commit).

        Returns ``(trial_tracker, final_hex, equivalent)`` for the hypothetical
        chain in which ``new_hex`` were accepted. The caller commits — by
        assigning ``chain.tracker = trial_tracker`` (see ``commit``) and advancing
        its own ``current`` — ONLY when ``equivalent`` is True.

        Why this exists: gating after ``record()`` leaves a rejected candidate
        committed to the chain. One rejecting transform then poisons every later
        candidate (the tracker never recovers), so the sample can reach a state
        where the gate rejects everything and no query is ever spent — a silent,
        permanent loss of search that looks merely like a weaker attack.

        ``JumpTracker.step`` mutates in place, so the candidate is stepped on a
        cheap ``clone()`` of the tracker state (a small int->[int,int] map), not
        on the live one — and not via a generic deepcopy of the chain."""
        trial = None if self.tracker is None else self.tracker.clone()
        trial = step_tracker(trial, cap, new_hex)
        final = finalize_tracker(trial, new_hex, EVM_MAX_SIZE)
        if verify_equivalent(self.original, final):
            return trial, final, True
        if final != new_hex and verify_equivalent(self.original, new_hex):
            return trial, new_hex, True
        return trial, final, False

    def commit(self, trial_tracker) -> None:
        """Accept a trial produced by ``trial_step``."""
        self.tracker = trial_tracker

    @staticmethod
    def tracker_is_active(tracker) -> bool:
        """tracker_active for a trial tracker (attribution of a rejection)."""
        return tracker is not None

    def finalize(self, current_hex: str) -> str:
        """Jump-fixed bytecode (or current_hex if tracking was disabled)."""
        return finalize_tracker(self.tracker, current_hex, EVM_MAX_SIZE)

    def finalize_equivalent(self, current_hex: str) -> Tuple[str, bool]:
        """Return (bytecode, is_equivalent). Prefer the tracker-finalized
        bytecode; if it is not execution-equivalent to the original, fall back to
        the per-transform-fixed bytecode; report whether the returned bytecode is
        verified equivalent to the original."""
        final = self.finalize(current_hex)
        if verify_equivalent(self.original, final):
            return final, True
        if final != current_hex and verify_equivalent(self.original, current_hex):
            return current_hex, True
        return final, False
