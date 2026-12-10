"""
Jump-target provenance tracking across a transform chain.

The per-transform address fixup (evm.insertion) re-detects jump targets
heuristically on the code it receives. After the first transform fragments the
code (e.g. FAKE_BRANCH inserting JUMPDESTs mid-basic-block), that detection becomes
unreliable, and later transforms shift bytes without remapping every jump.

JumpTracker fixes this soundly: detect jump targets ONCE on the clean original
(where detection is reliable), then follow every jump link by instruction
*position* through each transform's (final->input) orig_idx, plus the synthetic
links transforms create (dead-code wrapper jumps) and value adjustments they make
(JUMP_SPLIT's `target - r` split). At finalize, every tracked PUSH operand is
recomputed from its target JUMPDEST's current offset — no heuristics.

Usage (see agents/environment.py):

    from evm.insertion import capture_chain_step
    from evm.jump_tracker import JumpTracker

    tracker = JumpTracker(disassemble(original_hex))
    cur = original_hex
    for transform in chain:
        with capture_chain_step() as cap:
            cur, _ = transform.apply(cur)
        tracker.step(cap, len(disassemble(cur)))
    final_hex = tracker.finalize(cur)   # all jumps provably resolved
"""
from typing import Dict, List, Optional

from evm.disassembler import (
    Instruction, disassemble, assemble, recompute_offsets, normalize_hex,
)
from evm.opcodes import get_push_size
from evm.insertion import _find_jump_push_indices


class JumpTracker:
    """Tracks jump-target PUSH -> target-JUMPDEST links by instruction index."""

    def __init__(self, original_insts: List[Instruction]):
        # links: push_index -> [jumpdest_index, adjust]
        # the PUSH stores (jumpdest_offset - adjust); adjust is 0 except for
        # JUMP_SPLIT splits where the ADD reconstructs the true target.
        self.links: Dict[int, List[int]] = {}
        self.n_insts = len(original_insts)

        jd_off_to_idx = {ins.offset: i for i, ins in enumerate(original_insts)
                         if ins.opcode == 0x5B}
        for pi in _find_jump_push_indices(original_insts):
            ins = original_insts[pi]
            try:
                v = int(ins.operand, 16) if ins.operand else 0
            except ValueError:
                continue
            jd_idx = jd_off_to_idx.get(v)
            if jd_idx is not None:
                self.links[pi] = [jd_idx, 0]

    def clone(self) -> "JumpTracker":
        """Independent copy of the tracker state.

        ``step()`` mutates in place, so gating a CANDIDATE requires stepping a
        copy: a rejected candidate must not advance the live tracker, or one bad
        transform poisons the chain for the rest of the sample.

        The whole state is ``links`` (a small int->[int,int] map, one entry per
        tracked jump PUSH) plus ``n_insts``, so this is far cheaper than a
        generic ``copy.deepcopy`` of the tracker."""
        new = JumpTracker.__new__(JumpTracker)
        new.links = {k: [v[0], v[1]] for k, v in self.links.items()}
        new.n_insts = self.n_insts
        return new

    def step(self, cap, out_n_insts: int) -> None:
        """Advance the tracker across one applied transform.

        cap: the _StepCapture from evm.insertion.capture_chain_step().
        out_n_insts: number of instructions in the transform's output (sanity).
        """
        orig_idx = cap.orig_idx
        if orig_idx is None:
            # transform made no change to instruction structure (no-op / operand
            # only) -> identity map; links keep their positions.
            if out_n_insts != self.n_insts:
                # structure changed without a captured map: cannot track safely.
                raise _UntrackedStructureChange(
                    f"no orig_idx but instruction count {self.n_insts} -> {out_n_insts}")
            return

        if len(orig_idx) != out_n_insts:
            raise _UntrackedStructureChange(
                f"orig_idx length {len(orig_idx)} != output instructions {out_n_insts}")

        # remap existing links: old index -> new index
        old2new: Dict[int, int] = {}
        for new_i, old_i in enumerate(orig_idx):
            if old_i is not None:
                old2new[old_i] = new_i

        new_links: Dict[int, List[int]] = {}
        for push_old, (jd_old, adj) in self.links.items():
            np_ = old2new.get(push_old)
            nj = old2new.get(jd_old)
            if np_ is not None and nj is not None:
                new_links[np_] = [nj, adj]
            # if either endpoint vanished (no transform removes originals, so this
            # should not happen) the link is dropped rather than pointing wrong.

        # synthetic taken-jumps created by this transform (output index space)
        for push_i, jd_i, adj in cap.synthetic:
            new_links[push_i] = [jd_i, adj]

        # value adjustments (JUMP_SPLIT split) in output index space
        for push_i, extra in cap.adjusts:
            if push_i in new_links:
                new_links[push_i][1] += extra
            # an adjust with no link means the split PUSH was not a tracked jump
            # target on the original; JUMP_SPLIT only splits real jumps, so a
            # missing link would indicate an upstream tracking gap (surfaced by
            # the equivalence check rather than silently mis-set).

        self.links = new_links
        self.n_insts = out_n_insts

    def finalize(self, bytecode_hex: str) -> str:
        """Resolve every tracked PUSH operand from its target JUMPDEST's current
        offset, iterating to a fixed point over PUSH-size growth."""
        insts = disassemble(normalize_hex(bytecode_hex))
        if len(insts) != self.n_insts:
            raise _UntrackedStructureChange(
                f"finalize: {self.n_insts} tracked vs {len(insts)} instructions")

        for _ in range(8):
            insts = recompute_offsets(insts)
            changed = False
            for push_pos, (jd_pos, adj) in self.links.items():
                if push_pos >= len(insts) or jd_pos >= len(insts):
                    continue
                pins = insts[push_pos]
                pn = get_push_size(pins.opcode)
                if pn == 0:
                    continue
                target = insts[jd_pos].offset - adj
                if target < 0:
                    continue
                need = max(1, (target.bit_length() + 7) // 8)
                if need <= pn:
                    new_op = f"{target:0{pn * 2}x}"
                    if pins.operand != new_op:
                        insts[push_pos] = Instruction(pins.offset, pins.opcode, new_op)
                        changed = True
                else:
                    insts[push_pos] = Instruction(
                        pins.offset, 0x5F + need, f"{target:0{need * 2}x}")
                    changed = True
            if not changed:
                break
        return assemble(recompute_offsets(insts))


class _UntrackedStructureChange(Exception):
    """Raised when the tracker cannot follow a structural change. Callers should
    fall back to the per-transform-fixup bytecode (still deployable, just not
    globally re-verified) rather than emit a wrong remap."""
    pass


# ---------------------------------------------------------------------------
# Fail-safe helpers for agents. Any failure disables tracking for the sample
# and falls back to the per-transform-fixed bytecode (today's behaviour) — the
# fix can only make a sample better, never worse.
# ---------------------------------------------------------------------------

def new_tracker(original_hex: str):
    try:
        return JumpTracker(disassemble(normalize_hex(original_hex)))
    except Exception:
        return None


def step_tracker(tracker, cap, new_hex: str):
    """Advance the tracker across one accepted transform; return the tracker, or
    None to disable tracking for the rest of this sample on any failure."""
    if tracker is None:
        return None
    try:
        tracker.step(cap, len(disassemble(normalize_hex(new_hex))))
        return tracker
    except Exception:
        return None


def finalize_tracker(tracker, current_hex: str, max_bytes: Optional[int] = None) -> str:
    """Return the globally jump-fixed bytecode, or current_hex unchanged if
    tracking was disabled / failed / would exceed max_bytes."""
    if tracker is None:
        return current_hex
    try:
        out = tracker.finalize(current_hex)
    except Exception:
        return current_hex
    if max_bytes is not None and len(out) // 2 > max_bytes:
        return current_hex
    return out
