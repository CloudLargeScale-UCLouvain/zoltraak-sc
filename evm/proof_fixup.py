"""Proof-checked jump fixup.

install() changes these things, all inside the calling process:
  * transforms become insert-only: they never re-point a jump PUSH or a CODECOPY
    offset PUSH themselves (their value-based fixup in evm.insertion is off);
  * JumpTracker relocates exactly the PUSHes that evm.jump_analysis proved to be
    jump targets or CODECOPY source offsets on the clean original, by instruction
    identity (no value-based guessing, no re-detection on transformed code);
  * the byte ranges the original reads with CODECOPY are followed through the
    chain the same way and handed to every transform as protected regions, so
    no transform inserts into or rewrites copied data;
  * TrackedChain accepts a bytecode only if evm.jump_analysis.check() proves it
    equivalent to the original. There is no fallback to un-relocated code: a
    bytecode that cannot be proven is rejected.

The agents are unchanged: install() replaces the methods of TrackedChain, which
every agent imports. Undo = do not call install().
"""
from evm.disassembler import assemble, disassemble, normalize_hex
from evm.jump_analysis import analyse, check
from evm.jump_tracker import JumpTracker
from evm.validator import EVM_MAX_SIZE

_ANALYSES = {}   # original hex -> JumpAnalysis (GA builds a chain per candidate)
_COPIES = {}     # original hex -> copied ranges as (first inst, byte delta, last inst, byte delta)
_REGIONS = {}    # code state hex -> copied ranges at their offsets in that state
_MAX_REGIONS = 512


def _analysis(original):
    if original not in _ANALYSES:
        _ANALYSES[original] = analyse(original)
    return _ANALYSES[original]


def _containing(insts, off):
    """Index of the original instruction whose bytes contain offset off, or None."""
    for k, x in enumerate(insts):
        if x.offset <= off < x.offset + x.size:
            return k
    return None


def _copies(original, insts):
    """Byte ranges the original copies with CODECOPY, anchored to the instructions
    (as disassembled) that contain their first and last byte."""
    if original not in _COPIES:
        an = _analysis(original)
        ranges = {(int(insts[p].operand or "0", 16), s)
                  for p, sizes in an.copy_moved.items() for s in sizes}
        ranges |= set(an.copy_ranges)
        anchored = []
        for off, size in sorted(ranges):
            if size == 0:
                continue
            a, b = _containing(insts, off), _containing(insts, off + size - 1)
            if a is not None and b is not None:
                anchored.append((a, off - insts[a].offset, b, off + size - insts[b].offset))
        _COPIES[original] = anchored
    return _COPIES[original]


def _register(original, state_hex, state_insts, f2o):
    """Record where the original's copied ranges sit in this code state."""
    o2f = {o: f for f, o in enumerate(f2o) if o is not None}
    regions = []
    for a, da, b, db in _COPIES.get(original, ()):
        if a in o2f and b in o2f:
            regions.append((state_insts[o2f[a]].offset + da, state_insts[o2f[b]].offset + db))
    if len(_REGIONS) >= _MAX_REGIONS:
        _REGIONS.pop(next(iter(_REGIONS)))
    _REGIONS[normalize_hex(state_hex)] = regions


def _new_tracker(original):
    """Tracker linking each proven jump PUSH to its JUMPDEST, and each proven
    CODECOPY offset PUSH to the instruction holding the first copied byte. Carries
    f2o (current instruction index -> original index, None if inserted) for check()."""
    insts = disassemble(original)
    an = _analysis(original)
    jd = {x.offset: i for i, x in enumerate(insts) if x.opcode == 0x5B}
    tr = JumpTracker.__new__(JumpTracker)
    tr.links = {p: [jd[int(insts[p].operand or "0", 16)], 0] for p in an.reloc}
    for p in an.copy_moved:
        src = int(insts[p].operand or "0", 16)
        k = _containing(insts, src)
        if k is not None:                   # stored value = offset of k + (src - its offset)
            tr.links[p] = [k, insts[k].offset - src]
    tr.n_insts = len(insts)
    tr.f2o = list(range(len(insts)))
    _copies(original, insts)
    _register(original, original, insts, tr.f2o)
    return tr


def _step(original, tracker, cap, new_hex):
    """Copy of tracker advanced over one transform output, or None if it cannot follow."""
    if tracker is None:
        return None
    try:
        new_insts = disassemble(new_hex)
        tr = tracker.clone()
        tr.step(cap, len(new_insts))
    except Exception:
        return None
    step = cap.orig_idx if cap.orig_idx is not None else range(len(new_insts))
    tr.f2o = [None if o is None else tracker.f2o[o] for o in step]
    _register(original, new_hex, new_insts, tr.f2o)
    return tr


def _gate(original, tracker, current_hex):
    """(final bytecode, proven equivalent to original)."""
    if tracker is None:
        return current_hex, False
    try:
        final = tracker.finalize(current_hex)
    except Exception:
        return current_hex, False
    if len(final) // 2 > EVM_MAX_SIZE:
        return final, False
    return final, check(_analysis(original), original, final, tracker.f2o) is None


def _init(self, original_hex):
    self.original = normalize_hex(original_hex)
    try:
        self.tracker = _new_tracker(self.original)
    except Exception:
        self.tracker = None


def _record(self, cap, new_hex):
    self.tracker = _step(self.original, self.tracker, cap, new_hex)


def _trial_step(self, cap, new_hex):
    trial = _step(self.original, self.tracker, cap, new_hex)
    final, ok = _gate(self.original, trial, new_hex)
    return trial, final, ok


def _finalize(self, current_hex):
    """Proven-equivalent final bytecode; the original if the chain cannot be proven
    (so a caller that then queries it sees no evasion)."""
    final, ok = _gate(self.original, self.tracker, current_hex)
    return final if ok else self.original


def _finalize_equivalent(self, current_hex):
    return _gate(self.original, self.tracker, current_hex)


def install():
    """Call INSIDE each worker process, before the agents run."""
    import evm.insertion as _ins
    from agents.chain_finalize import TrackedChain
    detect = _ins.find_protected_regions

    def find_protected_regions(insts):
        # ranges followed from the original, plus whatever detection finds here
        known = _REGIONS.get(assemble(insts), [])
        return sorted(set(known) | set(detect(insts)))

    # Transforms keep no value-based PUSH fixup of their own: besides the finders,
    # _fix_push_jump_targets re-points any "PUSH x (PUSH f) JUMP" whose x equals a
    # JUMPDEST offset, which rewrites data constants and code embedded as data.
    # The tracker is the only authority on jump targets and CODECOPY offsets.
    _ins._find_jump_push_indices = lambda insts: set()
    _ins._find_codecopy_push_indices = lambda insts: set()
    _ins._fix_push_jump_targets = lambda insts, *args, **kwargs: insts
    _ins.find_protected_regions = find_protected_regions
    TrackedChain.__init__ = _init
    TrackedChain.record = _record
    TrackedChain.trial_step = _trial_step
    TrackedChain.finalize = _finalize
    TrackedChain.finalize_equivalent = _finalize_equivalent
    return True
