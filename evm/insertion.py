"""
Safe bytecode insertion with automatic jump target fixup.

All insertion utilities guarantee:
1. Insertion at instruction boundaries only (never inside PUSH operands)
2. Correct absolute JUMP targets for dead-code wrapper blocks
3. Automatic fixup of all existing PUSH+JUMP/JUMPI targets after insertion
"""

import contextlib
import random
from typing import Dict, List, Optional, Set, Tuple

from evm.disassembler import (
    Instruction, disassemble, assemble, recompute_offsets, normalize_hex,
)
from evm.opcodes import get_push_size, TERMINATING_OPCODES, _PUSH_SIZE_TABLE

# S5: local alias for the precomputed PUSH-size table. The stack simulations and
# detectors below indexed this ~271 M times/GA-run; a direct tuple index at the
# call site avoids the function-call overhead. `_PS[b]` returns exactly what
# get_push_size(b) did for every opcode byte b (0x00-0xFF).
_PS = _PUSH_SIZE_TABLE


# ---------------------------------------------------------------------------
# Chain jump-tracking capture (opt-in). When a capture context is active,
# _full_fixup records its (final -> input) orig_idx, and the insertion helpers
# / rewrite transforms record any synthetic taken-jump links they create. This
# lets a JumpTracker maintain jump-target provenance across a whole transform
# chain (see evm.jump_tracker). With no active context every hook is a no-op,
# so existing single-transform behaviour and all existing tests are unchanged.
# ---------------------------------------------------------------------------

class _StepCapture:
    __slots__ = ("orig_idx", "synthetic", "adjusts")

    def __init__(self):
        self.orig_idx: Optional[List[Optional[int]]] = None  # last _full_fixup: final->input
        self.synthetic: List[Tuple[int, int, int]] = []      # (push_idx, jd_idx, adjust)
        self.adjusts: List[Tuple[int, int]] = []             # (push_idx, extra_adjust)


_ACTIVE_CAPTURE: Optional["_StepCapture"] = None


@contextlib.contextmanager
def capture_chain_step():
    """Activate capture for one transform application. Yields a _StepCapture."""
    global _ACTIVE_CAPTURE
    prev = _ACTIVE_CAPTURE
    cap = _StepCapture()
    _ACTIVE_CAPTURE = cap
    try:
        yield cap
    finally:
        _ACTIVE_CAPTURE = prev


def _report_orig_idx(orig_idx: List[Optional[int]]) -> None:
    if _ACTIVE_CAPTURE is not None:
        _ACTIVE_CAPTURE.orig_idx = list(orig_idx)


def _report_synthetic_jump(push_idx: int, jd_idx: int, adjust: int = 0) -> None:
    """Register a taken synthetic jump (push -> jumpdest) in the transform's
    OUTPUT index space."""
    if _ACTIVE_CAPTURE is not None:
        _ACTIVE_CAPTURE.synthetic.append((push_idx, jd_idx, adjust))


def _report_adjust(push_idx: int, extra_adjust: int) -> None:
    """Register that the pushed jump target at push_idx is stored as
    (target_offset - extra_adjust) (e.g. a JUMP_SPLIT split)."""
    if _ACTIVE_CAPTURE is not None:
        _ACTIVE_CAPTURE.adjusts.append((push_idx, extra_adjust))


# ---------------------------------------------------------------------------
# Finding safe positions
# ---------------------------------------------------------------------------

def _last_is_truncated_push(instructions: List[Instruction]) -> bool:
    """True if the final instruction is a PUSH whose operand ran short of its
    declared width. `disassemble` only truncates at the end of the buffer, so a
    truncated PUSH is always the LAST instruction — typically the CBOR metadata /
    trailing data at the end of a contract being (mis)parsed as code. Inserting
    bytes *after* such an instruction makes it read into the inserted bytes on the
    next disassembly, shifting every downstream instruction by one and breaking
    assemble/disassemble stability (which the JumpTracker relies on). So the
    end-of-bytecode offset must NOT be offered as an insertion point in that case.
    """
    if not instructions:
        return False
    last = instructions[-1]
    pn = _PS[last.opcode]
    return pn > 0 and (len(last.operand) // 2) < pn


def find_instruction_boundaries(
    instructions: List[Instruction],
    protected_regions: Optional[List[Tuple[int, int]]] = None,
) -> List[int]:
    """Return byte offsets of every instruction start, plus the end-of-bytecode offset.
    If *protected_regions* is given, offsets inside any [start, end) range are excluded."""
    offsets = [inst.offset for inst in instructions]
    if instructions and not _last_is_truncated_push(instructions):
        last = instructions[-1]
        offsets.append(last.offset + last.size)
    if protected_regions:
        offsets = [o for o in offsets
                   if not any(s <= o < e for s, e in protected_regions)]
    return offsets


def find_safe_offsets(
    instructions: List[Instruction],
    protected_regions: Optional[List[Tuple[int, int]]] = None,
) -> List[int]:
    """
    Byte offsets where unreachable code can be inserted safely.

    A position is safe when it follows a terminating opcode (STOP, JUMP,
    RETURN, REVERT, INVALID, SELFDESTRUCT) **and** the next instruction is
    NOT a JUMPDEST (which would indicate reachability via a jump).

    The end of the bytecode is always safe.
    If *protected_regions* is given, offsets inside any [start, end) range are excluded.
    """
    offsets: List[int] = []
    for i, inst in enumerate(instructions):
        if inst.opcode in TERMINATING_OPCODES and i + 1 < len(instructions):
            nxt = instructions[i + 1]
            if nxt.opcode != 0x5B:          # not a reachable JUMPDEST
                offsets.append(nxt.offset)
    # End of bytecode — but NOT when the last instruction is a truncated PUSH
    # (trailing metadata); inserting after it corrupts disassembly stability.
    if instructions:
        if not _last_is_truncated_push(instructions):
            last = instructions[-1]
            offsets.append(last.offset + last.size)
    else:
        offsets.append(0)
    if protected_regions:
        offsets = [o for o in offsets
                   if not any(s <= o < e for s, e in protected_regions)]
    return sorted(set(offsets))


def _offset_to_index_map(instructions: List[Instruction]) -> Dict[int, int]:
    """Map byte offset -> instruction index.  Includes the end-of-bytecode."""
    m = {inst.offset: i for i, inst in enumerate(instructions)}
    if instructions:
        last = instructions[-1]
        m[last.offset + last.size] = len(instructions)
    return m


# ---------------------------------------------------------------------------
# Jump-target fixup
# ---------------------------------------------------------------------------

def _build_jumpdest_map(
    old_insts: List[Instruction],
    new_insts: List[Instruction],
    orig_idx: List[Optional[int]],
) -> Dict[int, int]:
    """old JUMPDEST offset -> new JUMPDEST offset."""
    m: Dict[int, int] = {}
    for new_inst, oi in zip(new_insts, orig_idx):
        if oi is not None and oi < len(old_insts):
            old_inst = old_insts[oi]
            if old_inst.opcode == 0x5B:
                m[old_inst.offset] = new_inst.offset
    return m


def _reaches_jump(insts: List[Instruction], start: int,
                   max_scan: int = 0) -> bool:
    """
    Starting from a PUSH at *start*, simulate the stack forward to check
    whether the pushed value reaches a JUMP/JUMPI as the destination
    operand.  Returns True if the value feeds into a jump.

    Scans until the end of the basic block (JUMP/JUMPI/terminator).
    If *max_scan* > 0, limits the scan to that many instructions
    (for testing); the default 0 means no limit.

    Tracks ``depth`` = number of stack items above our value (0 = top).
    """
    # Binary ops: pop 2, push 1
    _BIN = frozenset((
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,               # math
        0x0A, 0x0B, 0x10, 0x11, 0x12, 0x13, 0x14,               # cmp
        0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C, 0x1D,                # bitwise
        0x20,                                                       # KECCAK256
    ))
    # Ternary ops: pop 3, push 1  (ADDMOD, MULMOD)
    _TER3 = frozenset((0x08, 0x09))
    # Unary ops: pop 1, push 1  (NOT, ISZERO, BALANCE, EXTCODESIZE, …)
    _UN = frozenset((
        0x15, 0x19,                       # ISZERO, NOT
        0x31, 0x35, 0x3B, 0x3F, 0x40,     # BALANCE, CALLDATALOAD, EXTCODESIZE, EXTCODEHASH, BLOCKHASH
        0x51, 0x54,                       # MLOAD, SLOAD
    ))
    # Zero-push consumers: pop N, push 0
    _STORE2 = frozenset((0x52, 0x53, 0x55))  # MSTORE, MSTORE8, SSTORE: pop 2
    _COPY3  = frozenset((0x37, 0x39, 0x3E))  # CALLDATACOPY, CODECOPY, RETURNDATACOPY: pop 3
    # Pure pushers: pop 0, push 1
    _PUSH0 = frozenset((
        0x30, 0x32, 0x33, 0x34, 0x36, 0x38, 0x3A,         # ADDRESS, ORIGIN, CALLER, CALLVALUE, CALLDATASIZE, CODESIZE, GASPRICE
        0x3D, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,   # RETURNDATASIZE, COINBASE, TIMESTAMP, NUMBER, PREVRANDAO, GASLIMIT, CHAINID, SELFBALANCE
        0x48, 0x58, 0x59, 0x5A,                            # BASEFEE, PC, MSIZE, GAS
    ))

    depth = 0
    end = min(start + max_scan + 1, len(insts)) if max_scan > 0 else len(insts)
    for j in range(start + 1, end):
        op = insts[j].opcode

        if op == 0x56:               # JUMP: consumes top
            return depth == 0
        if op == 0x57:               # JUMPI: dest = top
            return depth == 0
        if op in TERMINATING_OPCODES:
            return False

        pn = _PS[op]
        if pn > 0:                   # PUSHn: pushes 1
            depth += 1
        elif op == 0x50:             # POP
            if depth == 0:
                return False         # our value was popped
            depth -= 1
        elif 0x80 <= op <= 0x8F:     # DUPn: copies item at depth (n-1)
            n = op - 0x7F            # DUP1→1, DUP2→2, …
            if depth == n - 1:
                depth = 0            # our value duplicated to top
            else:
                depth += 1
        elif 0x90 <= op <= 0x9F:     # SWAPn: swaps top with depth n
            n = op - 0x8F            # SWAP1→1, SWAP2→2, …
            if depth == 0:
                depth = n
            elif depth == n:
                depth = 0
            # else: unchanged
        elif op == 0x5B:             # JUMPDEST: no stack change
            pass
        elif op in _BIN:             # binary: pop 2, push 1
            if depth <= 1:
                # Special case: AND with large mask is identity for PUSH1/2
                # Pattern: PUSH_N(<mask>) AND — if mask >= 0xFFFF, the AND
                # preserves any PUSH1/PUSH2 value.  Solidity emits this for
                # address masking before JUMP (e.g. PUSH4(ffffffff) AND JUMP).
                if op == 0x16 and depth == 1 and j > 0:  # AND
                    prev = insts[j - 1]
                    prev_pn = _PS[prev.opcode]
                    if prev_pn > 0 and prev.operand:
                        try:
                            mask = int(prev.operand, 16)
                            if mask >= 0xFFFF:
                                depth = 0  # our value survives the AND
                                continue
                        except ValueError:
                            pass
                return False
            depth -= 1
        elif op in _TER3:            # ternary: pop 3, push 1  (net pop 2)
            if depth <= 2:
                return False
            depth -= 2
        elif op in _UN:              # unary: pop 1, push 1
            if depth == 0:
                return False
        elif op in _STORE2:          # pop 2, push 0
            if depth <= 1:
                return False
            depth -= 2
        elif op in _COPY3:           # pop 3, push 0
            if depth <= 2:
                return False
            depth -= 3
        elif op in _PUSH0:           # push 1, pop 0
            depth += 1
        elif op in (0xF0, 0xF1, 0xF2, 0xF4, 0xF5, 0xFA, 0xFF, 0x3C):
            return False             # CALL-family + EXTCODECOPY: too complex, bail out
        # LOG0-LOG4 (0xA0-0xA4): pop 2+N, push 0
        elif 0xA0 <= op <= 0xA4:
            n_pops = 2 + (op - 0xA0)
            if depth < n_pops:
                return False
            depth -= n_pops
        # else: unknown op, keep going (conservative)

    return False


def _persists_to_jump(insts: List[Instruction], start: int) -> bool:
    """
    True if the value pushed at *start* behaves like a jump target (survives
    on the stack to a JUMP/JUMPI), False if it is a scalar consumed in place
    (memory pointer, storage slot, mask, numeric constant).

    The discriminator is *immediate* use, which is reliable, rather than a
    long-range stack simulation, which is not:

      - A non-target scalar is consumed while it is still on top of the
        stack, before anything is pushed over it — e.g. ``PUSH1 0x40; MLOAD``
        or ``PUSH value; PUSH offset; MSTORE``.  Returns False.
      - A return address is *buried* — a PUSH or DUP puts the call's
        arguments on top of it — and is consumed only much later by the
        call's terminating JUMP.  Returns True.

    Only an unambiguous depth-0 consumption *before* the value is buried
    counts as "not a target".  The moment a PUSH buries it, or a DUP/SWAP
    makes single-value depth tracking unreliable, we bias to True: a missed
    remap breaks a real jump (the severe failure), whereas an extra remap of
    a coincidental match is almost always harmless.  Crucially this avoids
    the fragile long-range simulation that mis-tracks a return address
    through DUP / MSTORE / KECCAK256 argument-encoding and wrongly reports it
    as consumed (which leaves the jump target un-fixed).
    """
    # Opcodes that consume their top operand (so they would consume our value
    # only if it is still the top of stack, i.e. depth 0).
    _UN = frozenset((
        0x15, 0x19, 0x31, 0x35, 0x3B, 0x3F, 0x40, 0x51, 0x54,
    ))
    _BIN = frozenset((
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x0A, 0x0B, 0x10, 0x11, 0x12, 0x13, 0x14,
        0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C, 0x1D, 0x20,
    ))
    _STORE2 = frozenset((0x52, 0x53, 0x55))

    depth = 0
    for j in range(start + 1, len(insts)):
        op = insts[j].opcode
        if op in (0x56, 0x57):           # JUMP/JUMPI: reached alive -> target
            return True
        if op in TERMINATING_OPCODES:
            return False
        if _PS[op] > 0:        # a push buries our value
            depth += 1
            continue
        if 0x80 <= op <= 0x9F:           # DUP/SWAP: tracking now unreliable
            return True                  # -> treat as saved (safe bias)
        if op == 0x50:                   # POP
            if depth == 0:
                return False
            depth -= 1
        elif op in _UN:                  # unary consumer (MLOAD, ISZERO, ...)
            if depth == 0:
                return False
        elif op in _BIN:                 # binary consumer (ADD, AND, KECCAK, ...)
            if depth == 0:
                return False
            depth -= 1
        elif op in _STORE2:              # MSTORE/MSTORE8/SSTORE
            if depth == 0:
                return False
            depth -= 2 if depth >= 2 else depth
        # else: opcode does not consume our top operand; keep scanning
    return False


def _find_jump_push_indices(insts: List[Instruction]) -> Set[int]:
    """
    Identify indices of PUSH instructions that push jump targets.

    For each PUSH1/PUSH2 whose value equals a JUMPDEST offset, uses three
    strategies:

      1. **Stack simulation** (`_reaches_jump`): tracks the pushed value
         forward through stack operations to see if it reaches JUMP/JUMPI
         as the top-of-stack operand.  Catches direct targets and complex
         patterns like ``PUSH target ... DUP2 ... JUMP``.

      2. **Backward scan from direct targets**: scans backwards from each
         direct-target PUSH past PUSHes, pure-push opcodes, and DUPs.
         Catches simple call-setup sequences.

      3. **Forward scan for return addresses**: for unflagged PUSHes, scans
         forward to find if there is a flagged direct target between the
         PUSH and the next JUMP/JUMPI in the same basic block.  This catches
         return-address PUSHes separated from the direct target by complex
         argument-setup code (SWAP, AND, MLOAD, comparisons, etc.) that
         strategies 1 and 2 cannot cross.
    """
    jd_offsets = {inst.offset for inst in insts if inst.opcode == 0x5B}

    # Pure-push opcodes (pop 0, push 1) that appear in call-setup sequences
    _PUSH0_SET = frozenset((0x3D, 0x36, 0x38, 0x42, 0x43, 0x5A))

    # Strategy 1: direct stack simulation
    direct_targets: Set[int] = set()
    for i, inst in enumerate(insts):
        push_n = _PS[inst.opcode]
        if push_n == 0 or push_n > 2:
            continue
        try:
            val = int(inst.operand, 16) if inst.operand else 0
        except ValueError:
            continue
        if val not in jd_offsets:
            continue
        if _reaches_jump(insts, i):
            direct_targets.add(i)

    result = set(direct_targets)

    # Strategy 2: backward scan from direct targets
    for dt in direct_targets:
        for k in range(dt - 1, max(dt - 10, -1), -1):
            op = insts[k].opcode
            pn = _PS[op]
            if pn > 0:
                if pn <= 2:
                    try:
                        val = int(insts[k].operand, 16) if insts[k].operand else 0
                    except ValueError:
                        break
                    if val in jd_offsets:
                        result.add(k)
            elif op in _PUSH0_SET:
                pass
            elif 0x80 <= op <= 0x8F:
                pass
            else:
                break

    # Strategy 3: forward scan for return addresses
    # Pattern: PUSH2(ret_addr) [arg setup: SWAP, AND, MLOAD, ...] PUSH2(func) JUMP
    # The return address is buried under arguments when JUMP fires, so
    # _reaches_jump (depth != 0) misses it.  But if there is a confirmed
    # direct target (from Strategy 1) between this PUSH and the next
    # JUMP/JUMPI in the same basic block, this PUSH is almost certainly
    # a return address pushed before a function call.
    #
    # Guard: value-equals-a-JUMPDEST-offset is necessary but not sufficient.
    # A small constant (memory pointer like 0x40, storage slot, mask) can
    # coincidentally match a JUMPDEST offset created by an earlier insertion
    # pass.  We additionally require _persists_to_jump: the value must still
    # be on the stack when the JUMP/JUMPI fires.  A genuine return address
    # survives unconsumed to its terminating JUMP; a memory pointer is
    # consumed by MLOAD (etc.) first and is correctly skipped.
    for i, inst in enumerate(insts):
        if i in result:
            continue
        push_n = _PS[inst.opcode]
        if push_n == 0 or push_n > 2:
            continue
        try:
            val = int(inst.operand, 16) if inst.operand else 0
        except ValueError:
            continue
        if val not in jd_offsets:
            continue
        # Scan forward: is there a direct target before the next JUMP/JUMPI?
        found_direct = False
        for j in range(i + 1, len(insts)):
            op_j = insts[j].opcode
            if j in direct_targets:
                found_direct = True
            if op_j in (0x56, 0x57):  # JUMP/JUMPI
                if found_direct and _persists_to_jump(insts, i):
                    result.add(i)
                break
            if op_j == 0x5B:           # JUMPDEST — basic block boundary
                break
            if op_j in TERMINATING_OPCODES:
                break

    return result


def _find_split_jump_pushes(
    insts: List[Instruction],
) -> Dict[int, Tuple[int, int]]:
    """
    Detect JUMP_SPLIT split patterns:

        PUSH a ; <noops>; PUSH1 r ; <noops>; ADD ; <noops>; JUMPI

    where ``(a + r) mod 2**256`` is a JUMPDEST offset in ``insts``.

    "Noops" tolerated between components are stack-neutral: bare
    ``JUMPDEST``, the 5-entry LIVE_NOPS NOP palette (DUP1/ADDRESS/
    CALLDATASIZE/CODESIZE/GAS each followed by POP), and never-taken
    FAKE_BRANCH links (``PUSH1 00; PUSH2 X; JUMPI``).

    Returns a dict mapping the leading PUSH's index to ``(r_push_index,
    r_value)``.  Used by ``_fix_push_jump_targets`` strategy (d) so that
    later transforms re-anchor the split's leading PUSH when the target
    JUMPDEST moves.
    """
    jd_offsets = {i.offset for i in insts if i.opcode == 0x5B}
    NOP_PAIRS = frozenset({
        (0x80, 0x50), (0x30, 0x50), (0x36, 0x50),
        (0x38, 0x50), (0x5A, 0x50),
    })

    def skip_noop(k: int) -> int:
        while k < len(insts):
            if insts[k].opcode == 0x5B:
                k += 1
                continue
            if (k + 1 < len(insts)
                    and (insts[k].opcode, insts[k + 1].opcode) in NOP_PAIRS):
                k += 2
                continue
            # Never-taken JUMPI link: PUSH1 00; PUSH2 <X>; JUMPI
            if (k + 2 < len(insts)
                    and insts[k].opcode == 0x60
                    and insts[k].operand == "00"
                    and insts[k + 1].opcode == 0x61
                    and insts[k + 2].opcode == 0x57):
                k += 3
                continue
            return k
        return k

    result: Dict[int, Tuple[int, int]] = {}
    for i in range(len(insts) - 3):
        a = insts[i]
        if _PS[a.opcode] == 0:
            continue
        k2 = skip_noop(i + 1)
        # Accept any PUSH for the r-component. JUMP_SPLIT emits PUSH1 r
        # originally, but PUSH_EXTEND may zero-extend it to PUSH2+ later.
        # Zero-extension preserves the numeric value, so r is still correct;
        # we just need the detector to keep recognizing the shape.
        if k2 >= len(insts) or _PS[insts[k2].opcode] == 0:
            continue
        k3 = skip_noop(k2 + 1)
        if k3 >= len(insts) or insts[k3].opcode != 0x01:
            continue
        k4 = skip_noop(k3 + 1)
        if k4 >= len(insts) or insts[k4].opcode != 0x57:
            continue
        try:
            a_val = int(a.operand, 16) if a.operand else 0
            r_val = int(insts[k2].operand, 16) if insts[k2].operand else 0
        except ValueError:
            continue
        # JUMP_SPLIT's construction: r is always in [1, 255] (PUSH1-range).
        # PUSH_EXTEND zero-extends to PUSH2+ but preserves the numeric value,
        # so r_val <= 255 is invariant across every fix pipeline.  This
        # filter tightens the detector to JUMP_SPLIT's specific shape and
        # rules out coincidental PUSH+PUSH+ADD+JUMPI arithmetic patterns
        # (e.g. hand-written assembly with computed jump targets) whose
        # summands happen to land on a JUMPDEST.
        if r_val == 0 or r_val > 0xFF:
            continue
        total = (a_val + r_val) & ((1 << 256) - 1)
        if total in jd_offsets:
            result[i] = (k2, r_val)
    return result


def _fix_push_jump_targets(
    insts: List[Instruction],
    jd_map: Dict[int, int],
    skip: Set[int],
    old_insts: Optional[List[Instruction]] = None,
    orig_idx: Optional[List[Optional[int]]] = None,
    old_jump_push_idx: Optional[Set[int]] = None,
    old_splits: Optional[Dict[int, Tuple[int, int]]] = None,
) -> List[Instruction]:
    """
    Update PUSH operands whose values correspond to JUMPDEST offsets that
    moved.  *skip* contains indices of inserted instructions that must not
    be touched.

    Uses three strategies:
      (a) Pattern matching on the *new* instruction list — catches direct
          PUSH+JUMP and PUSH+PUSH+JUMP patterns that survived insertion.
      (b) Tracking from the *old* instruction list via orig_idx — catches
          return-address PUSHes whose surrounding pattern was broken by
          inserted instructions (e.g., FAKE_BRANCH inserting between PUSH and
          PUSH+JUMP).
      (d) JUMP_SPLIT split detection — catches
          ``PUSH a; PUSH1 r; ADD; JUMPI`` pairs where neither component
          PUSH's operand is itself a JUMPDEST offset, so strategies (a)
          and (b) can't flag them.  Without (d), any transform run after
          JUMP_SPLIT that shifts bytes silently breaks the split.
    """
    # --- Pre-compute: which original indices were jump-target PUSHes? ---
    # old_jump_push_idx depends only on old_insts, so _full_fixup computes it
    # once and threads it through both passes; recompute only if a direct
    # caller did not supply it.
    if old_jump_push_idx is None:
        old_jump_push_idx = set()
        if old_insts is not None:
            old_jump_push_idx = _find_jump_push_indices(old_insts)

    out = list(insts)
    for i in range(len(out)):
        if i in skip:
            continue
        inst = out[i]
        push_n = _PS[inst.opcode]
        if push_n == 0:
            continue

        # Strategy (a): pattern match on new instruction list,
        # skipping over inserted instructions so that e.g. a JUMPDEST
        # inserted between PUSH and JUMP doesn't break recognition.
        # We need at most 3 non-inserted instructions to check patterns;
        # scan up to i+10 to tolerate a few insertions in between.
        is_target = False
        following: List[Instruction] = []
        for k in range(i + 1, min(i + 10, len(out))):
            if k in skip:
                continue
            following.append(out[k])
            if len(following) >= 3:
                break
        if following:
            nxt = following[0]
            # Pattern 1: PUSH <target> JUMP/JUMPI
            if nxt.opcode in (0x56, 0x57):
                is_target = True
            # Pattern 2: PUSH <ret> PUSH <func> JUMP/JUMPI
            elif (len(following) >= 2
                  and _PS[nxt.opcode] > 0
                  and following[1].opcode in (0x56, 0x57)):
                is_target = True

        # Strategy (b): this instruction's original was a jump-target PUSH
        if not is_target and orig_idx is not None and orig_idx[i] is not None:
            if orig_idx[i] in old_jump_push_idx:
                is_target = True

        if not is_target:
            continue

        # Always look up the ORIGINAL operand value to avoid double-mapping
        # when _full_fixup runs multiple passes.  On pass 2, inst.operand
        # already holds the pass-1 result, which could itself be a jd_map
        # key (e.g., old_A → B on pass 1, then B → C on pass 2).
        try:
            if (orig_idx is not None and orig_idx[i] is not None
                    and old_insts is not None and orig_idx[i] < len(old_insts)):
                old_target = int(old_insts[orig_idx[i]].operand, 16) \
                    if old_insts[orig_idx[i]].operand else 0
            else:
                old_target = int(inst.operand, 16) if inst.operand else 0
        except ValueError:
            continue
        if old_target not in jd_map:
            continue
        new_target = jd_map[old_target]
        if new_target == old_target:
            continue
        max_val = (1 << (push_n * 8)) - 1
        if new_target <= max_val:
            out[i] = Instruction(
                offset=inst.offset,
                opcode=inst.opcode,
                operand=f"{new_target:0{push_n * 2}x}",
            )
        else:
            # Upgrade PUSH size (e.g. PUSH1 -> PUSH2)
            new_n = push_n
            while new_target > (1 << (new_n * 8)) - 1:
                new_n += 1
            out[i] = Instruction(
                offset=inst.offset,
                opcode=0x5F + new_n,
                operand=f"{new_target:0{new_n * 2}x}",
            )

    # Strategy (d): JUMP_SPLIT split PUSHes.
    # Detect PUSH a ; (noops) ; PUSH1 r ; (noops) ; ADD ; (noops) ; JUMPI
    # patterns in ``old_insts``, translate to new_insts indices via
    # orig_idx, and rewrite the leading PUSH's operand so that
    # (new_a + r) equals the new offset of the JUMPDEST the split
    # originally targeted.
    if old_insts is not None and orig_idx is not None:
        # old_splits depends only on old_insts; reuse the value _full_fixup
        # computed once when supplied, else compute it here for direct callers.
        if old_splits is None:
            old_splits = _find_split_jump_pushes(old_insts)
        old_to_new: Dict[int, int] = {
            oi: new_i for new_i, oi in enumerate(orig_idx) if oi is not None
        }
        for old_a_idx, (_old_r_idx, r_val) in old_splits.items():
            new_a_idx = old_to_new.get(old_a_idx)
            if new_a_idx is None or new_a_idx in skip:
                continue
            a_inst = out[new_a_idx]
            push_n = _PS[a_inst.opcode]
            if push_n == 0:
                continue
            try:
                current_val = int(a_inst.operand, 16) if a_inst.operand else 0
            except ValueError:
                continue
            old_sum = (current_val + r_val) & ((1 << 256) - 1)
            if old_sum not in jd_map:
                continue
            new_val = (jd_map[old_sum] - r_val) & ((1 << 256) - 1)
            if new_val == current_val:
                continue
            max_val = (1 << (push_n * 8)) - 1
            if new_val <= max_val:
                out[new_a_idx] = Instruction(
                    offset=a_inst.offset,
                    opcode=a_inst.opcode,
                    operand=f"{new_val:0{push_n * 2}x}",
                )
            else:
                new_n = push_n
                while new_val > (1 << (new_n * 8)) - 1:
                    new_n += 1
                out[new_a_idx] = Instruction(
                    offset=a_inst.offset,
                    opcode=0x5F + new_n,
                    operand=f"{new_val:0{new_n * 2}x}",
                )
    return out


def _full_fixup(
    old_insts: List[Instruction],
    new_insts: List[Instruction],
    orig_idx: List[Optional[int]],
    skip: Set[int],
) -> List[Instruction]:
    """Recompute offsets, build JUMPDEST map, fix targets.  Two passes for
    stability (a PUSH-size upgrade shifts offsets)."""
    _report_orig_idx(orig_idx)  # chain-tracking hook (no-op unless capturing)
    old_cc_push = _find_codecopy_push_indices(old_insts)
    # These detectors depend only on old_insts (constant across both passes),
    # so compute them once here instead of re-running inside each
    # _fix_push_jump_targets call.
    old_jump_push_idx = _find_jump_push_indices(old_insts)
    old_splits = _find_split_jump_pushes(old_insts)
    # NOTE: the two passes are NOT just for absorbing PUSH-width upgrades — pass 2
    # also converges operand VALUES. The strategy-(d) split-jump remap in
    # _fix_push_jump_targets rewrites the leading PUSH from its *current* operand
    # (not the original), so it is non-idempotent across passes: ~20% of calls
    # change a target value on pass 2 with NO size change (verified). A
    # "size-unchanged -> skip pass 2" early-exit is therefore UNSOUND (it broke
    # byte-identity on 1/20 samples) and was reverted. Any cheaper convergence
    # test must detect value changes, not just widening.
    for _ in range(2):
        new_insts = recompute_offsets(new_insts)
        jd_map = _build_jumpdest_map(old_insts, new_insts, orig_idx)
        new_insts = _fix_push_jump_targets(
            new_insts, jd_map, skip,
            old_insts=old_insts, orig_idx=orig_idx,
            old_jump_push_idx=old_jump_push_idx, old_splits=old_splits,
        )
        anchors = _build_offset_anchors(old_insts, new_insts, orig_idx)
        new_insts = _fix_push_codecopy_targets(
            new_insts, anchors, skip, old_insts, orig_idx,
            old_cc_push=old_cc_push,
        )
    return recompute_offsets(new_insts)


# ---------------------------------------------------------------------------
# CODECOPY offset fixup (Solution D) and protected regions (Solution F)
# ---------------------------------------------------------------------------

def _reaches_codecopy_arg(insts: List[Instruction], start: int,
                          target_depth: int, max_scan: int = 0) -> bool:
    """
    Check if PUSH at *start* reaches CODECOPY (0x39) at *target_depth*
    on the stack (1 = offset arg, 2 = size arg).
    Same stack-simulation approach as ``_reaches_jump``.
    """
    _BIN = frozenset((
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x0A, 0x0B, 0x10, 0x11, 0x12, 0x13, 0x14,
        0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C, 0x1D, 0x20,
    ))
    _TER3 = frozenset((0x08, 0x09))   # ADDMOD, MULMOD: pop 3, push 1
    _UN = frozenset((
        0x15, 0x19,
        0x31, 0x35, 0x3B, 0x3F, 0x40,
        0x51, 0x54,
    ))
    _STORE2 = frozenset((0x52, 0x53, 0x55))
    _COPY3 = frozenset((0x37, 0x39, 0x3E))
    _PUSH0 = frozenset((
        0x30, 0x32, 0x33, 0x34, 0x36, 0x38, 0x3A,
        0x3D, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        0x48, 0x58, 0x59, 0x5A,
    ))

    depth = 0
    end = min(start + max_scan + 1, len(insts)) if max_scan > 0 else len(insts)
    for j in range(start + 1, end):
        op = insts[j].opcode

        if op == 0x39:                   # CODECOPY
            return depth == target_depth
        if op in (0x56, 0x57):           # JUMP/JUMPI — basic block end
            return False
        if op in TERMINATING_OPCODES:
            return False

        pn = _PS[op]
        if pn > 0:
            depth += 1
        elif op == 0x50:                 # POP
            if depth == 0:
                return False
            depth -= 1
        elif 0x80 <= op <= 0x8F:         # DUPn
            n = op - 0x7F
            if depth == n - 1:
                depth = 0
            else:
                depth += 1
        elif 0x90 <= op <= 0x9F:         # SWAPn
            n = op - 0x8F
            if depth == 0:
                depth = n
            elif depth == n:
                depth = 0
        elif op == 0x5B:                 # JUMPDEST
            pass
        elif op in _BIN:
            if depth <= 1:
                return False
            depth -= 1
        elif op in _TER3:               # ternary: pop 3, push 1  (net pop 2)
            if depth <= 2:
                return False
            depth -= 2
        elif op in _UN:
            if depth == 0:
                return False
        elif op in _STORE2:
            if depth <= 1:
                return False
            depth -= 2
        elif op in _COPY3:
            if depth <= 2:
                return False
            depth -= 3
        elif op in _PUSH0:
            depth += 1
        elif op in (0xF0, 0xF1, 0xF2, 0xF4, 0xF5, 0xFA, 0xFF, 0x3C):
            return False
        elif 0xA0 <= op <= 0xA4:
            n_pops = 2 + (op - 0xA0)
            if depth < n_pops:
                return False
            depth -= n_pops
    return False


def _find_codecopy_push_indices(insts: List[Instruction]) -> Set[int]:
    """Indices of PUSH instructions whose values feed CODECOPY as the offset arg.

    Returns an empty set when the bytecode contains no CODECOPY, avoiding the
    O(PUSH × basic-block) stack simulation scan entirely.
    """
    if not insts or not any(i.opcode == 0x39 for i in insts):
        return set()
    code_size = insts[-1].offset + insts[-1].size
    result: Set[int] = set()
    for i, inst in enumerate(insts):
        pn = _PS[inst.opcode]
        if pn == 0:
            continue
        try:
            val = int(inst.operand, 16) if inst.operand else 0
        except ValueError:
            continue
        if val > code_size:
            continue
        if _reaches_codecopy_arg(insts, i, target_depth=1):
            result.add(i)
    return result


def _build_offset_anchors(
    old_insts: List[Instruction],
    new_insts: List[Instruction],
    orig_idx: List[Optional[int]],
) -> List[Tuple[int, int]]:
    """Sorted (old_offset, new_offset) anchor pairs for general offset translation."""
    pairs: List[Tuple[int, int]] = []
    for new_inst, oi in zip(new_insts, orig_idx):
        if oi is not None and oi < len(old_insts):
            pairs.append((old_insts[oi].offset, new_inst.offset))
    if old_insts and new_insts:
        old_end = old_insts[-1].offset + old_insts[-1].size
        new_end = new_insts[-1].offset + new_insts[-1].size
        pairs.append((old_end, new_end))
    pairs.sort()
    if not pairs:
        return pairs
    deduped = [pairs[0]]
    for p in pairs[1:]:
        if p[0] != deduped[-1][0]:
            deduped.append(p)
    return deduped


def _translate_offset(old_offset: int, anchors: List[Tuple[int, int]]) -> int:
    """Map an old byte offset to the new offset using sorted anchor pairs."""
    if not anchors:
        return old_offset
    if old_offset <= anchors[0][0]:
        return anchors[0][1] + (old_offset - anchors[0][0])
    lo, hi = 0, len(anchors) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if anchors[mid][0] <= old_offset:
            lo = mid
        else:
            hi = mid - 1
    base_old, base_new = anchors[lo]
    return base_new + (old_offset - base_old)


def _fix_push_codecopy_targets(
    insts: List[Instruction],
    anchors: List[Tuple[int, int]],
    skip: Set[int],
    old_insts: List[Instruction],
    orig_idx: List[Optional[int]],
    old_cc_push: Optional[Set[int]] = None,
) -> List[Instruction]:
    """Update PUSH operands that feed CODECOPY as the offset argument.

    old_cc_push can be precomputed once by the caller (it depends only on
    old_insts, not the current pass).  Left optional for direct callers.
    """
    if old_cc_push is None:
        old_cc_push = _find_codecopy_push_indices(old_insts)
    new_cc_push = _find_codecopy_push_indices(insts)

    out = list(insts)
    for i in range(len(out)):
        if i in skip:
            continue
        inst = out[i]
        push_n = _PS[inst.opcode]
        if push_n == 0:
            continue

        is_cc = i in new_cc_push
        if not is_cc and orig_idx is not None and orig_idx[i] is not None:
            is_cc = orig_idx[i] in old_cc_push
        if not is_cc:
            continue

        # Use the ORIGINAL operand value to avoid double-mapping across passes
        try:
            if (orig_idx is not None and orig_idx[i] is not None
                    and orig_idx[i] < len(old_insts)):
                old_val = int(old_insts[orig_idx[i]].operand, 16) \
                    if old_insts[orig_idx[i]].operand else 0
            else:
                old_val = int(inst.operand, 16) if inst.operand else 0
        except ValueError:
            continue

        new_val = _translate_offset(old_val, anchors)
        if new_val == old_val:
            continue
        max_val = (1 << (push_n * 8)) - 1
        if new_val <= max_val:
            out[i] = Instruction(inst.offset, inst.opcode,
                                 f"{new_val:0{push_n * 2}x}")
        else:
            new_n = push_n
            while new_val > (1 << (new_n * 8)) - 1:
                new_n += 1
            out[i] = Instruction(inst.offset, 0x5F + new_n,
                                 f"{new_val:0{new_n * 2}x}")
    return out


def _detect_codesize_codecopy_size(insts: List[Instruction],
                                   codecopy_idx: int) -> Optional[int]:
    """If CODECOPY uses a CODESIZE-based offset (``CODESIZE - K``), return K.
    Returns None if the pattern is not recognised."""
    i = codecopy_idx
    for k in range(i - 1, max(i - 12, -1), -1):
        if insts[k].opcode != 0x38:     # CODESIZE
            continue
        # Require a SUB between CODESIZE and CODECOPY
        for j in range(k + 1, i):
            if insts[j].opcode != 0x03:  # SUB
                continue
            # Size PUSH is typically adjacent to CODESIZE
            for m in (k - 1, k + 1):
                if 0 <= m < len(insts):
                    pn = _PS[insts[m].opcode]
                    if pn > 0 and insts[m].operand:
                        try:
                            return int(insts[m].operand, 16)
                        except ValueError:
                            pass
            # DUP pattern: PUSH size DUP1 CODESIZE SUB
            if (k >= 2
                    and 0x80 <= insts[k - 1].opcode <= 0x8F):
                pn = _PS[insts[k - 2].opcode]
                if pn > 0 and insts[k - 2].operand:
                    try:
                        return int(insts[k - 2].operand, 16)
                    except ValueError:
                        pass
            return None
        return None
    return None


def find_protected_regions(
    instructions: List[Instruction],
) -> List[Tuple[int, int]]:
    """
    Detect byte ranges ``[start, end)`` read by CODECOPY.

    Handles:
    - Static offsets: both offset and size are PUSH constants
    - CODESIZE-based: offset = CODESIZE - K → protects ``[total - K, total)``
    - Unresolvable patterns are silently skipped
    """
    if not instructions:
        return []
    total_size = instructions[-1].offset + instructions[-1].size
    regions: List[Tuple[int, int]] = []

    for i, inst in enumerate(instructions):
        if inst.opcode != 0x39:          # CODECOPY
            continue

        offset_val = size_val = None
        for k in range(max(0, i - 20), i):
            pn = _PS[instructions[k].opcode]
            if pn == 0:
                continue
            try:
                val = int(instructions[k].operand, 16) \
                    if instructions[k].operand else 0
            except ValueError:
                continue
            if _reaches_codecopy_arg(instructions, k, target_depth=1):
                offset_val = val
            if _reaches_codecopy_arg(instructions, k, target_depth=2):
                size_val = val

        if offset_val is not None and size_val is not None:
            regions.append((offset_val, offset_val + size_val))
            continue

        # CODESIZE-based dynamic offset.
        # Use total_size + 1 (not total_size) as the upper bound so the
        # half-open filter ``s <= o < e`` also excludes end-of-bytecode
        # (o == total_size).  Appending there would leave the data at its
        # original offset while CODESIZE returns a larger value, so
        # ``CODECOPY(CODESIZE() - K, K)`` would read past the data into
        # the newly inserted bytes.
        cs_size = _detect_codesize_codecopy_size(instructions, i)
        if cs_size is not None:
            regions.append((total_size - cs_size, total_size + 1))

    return regions


# ---------------------------------------------------------------------------
# Public API: insert wrapped dead-code blocks
# ---------------------------------------------------------------------------

_WRAPPER_SENTINEL = "dead"   # impossible hex operand -> identifies our PUSH2s


def insert_dead_code_blocks(
    bytecode_hex: str,
    payloads: List[str],
    record: Optional[dict] = None,
    protected_regions: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[str, dict]:
    """
    Insert unreachable dead-code blocks at safe positions.

    Each payload is wrapped in::

        PUSH2 <abs_target>  JUMP  <payload>  JUMPDEST

    Existing PUSH+JUMP/JUMPI targets are automatically fixed.

    Args:
        bytecode_hex: hex bytecode (no 0x prefix)
        payloads:     list of payload hex strings (one per block)
        record:       replay record from a previous call

    Returns:
        (new_bytecode_hex, record)
    """
    bytecode_hex = normalize_hex(bytecode_hex)
    old_insts = disassemble(bytecode_hex)

    if not payloads:
        return bytecode_hex, {"empty": True}

    if protected_regions is None:
        protected_regions = find_protected_regions(old_insts)

    # -- choose insertion indices ----------------------------------------
    safe_offsets = find_safe_offsets(old_insts, protected_regions)
    off2idx = _offset_to_index_map(old_insts)
    safe_indices = sorted({off2idx[o] for o in safe_offsets if o in off2idx})

    if not safe_indices:
        return bytecode_hex, {"no_safe": True}

    if record is not None:
        selected = record["sel"]
        used_payloads = record["pay"]
    else:
        n = min(len(payloads), len(safe_indices))
        selected = sorted(random.sample(safe_indices, n), reverse=True)
        used_payloads = payloads[:n]

    # -- build modified instruction list ---------------------------------
    all_insts: List[Instruction] = list(old_insts)
    orig_idx: List[Optional[int]] = list(range(len(old_insts)))
    wrapper_push_tag: Set[int] = set()        # absolute list indices of our PUSH2s

    for bi, idx in enumerate(selected):
        ph = used_payloads[bi] if bi < len(used_payloads) else used_payloads[-1]
        p_insts = disassemble(ph)

        # Ensure the payload is instruction-aligned: if its last instruction is a
        # PUSH whose operand ran off the end of the payload hex, its operand would
        # otherwise swallow the following JUMPDEST byte when the whole contract is
        # re-disassembled, making assemble()/disassemble() non-round-tripping.
        # Pad the truncated operand with zero bytes so the block's boundaries are
        # stable. The payload is dead code (after JUMP), so this is inert.
        if p_insts:
            last = p_insts[-1]
            pn = _PS[last.opcode]
            if pn > 0 and len(last.operand) // 2 < pn:
                p_insts[-1] = Instruction(
                    last.offset, last.opcode,
                    last.operand + "00" * (pn - len(last.operand) // 2),
                )

        push2 = Instruction(0, 0x61, _WRAPPER_SENTINEL)
        jump  = Instruction(0, 0x56)
        jdest = Instruction(0, 0x5B)
        block = [push2, jump] + p_insts + [jdest]
        tags  = [None] * len(block)

        all_insts = all_insts[:idx] + block + all_insts[idx:]
        orig_idx  = orig_idx[:idx]  + tags  + orig_idx[idx:]

    # -- fix wrapper PUSH2 targets (sentinel -> real offset) -------------
    all_insts = recompute_offsets(all_insts)
    skip: Set[int] = set()
    for i, inst in enumerate(all_insts):
        if (inst.opcode == 0x61
                and inst.operand == _WRAPPER_SENTINEL
                and orig_idx[i] is None):
            # scan forward for the wrapper's own JUMPDEST
            for j in range(i + 2, len(all_insts)):
                if all_insts[j].opcode == 0x5B and orig_idx[j] is None:
                    all_insts[i] = Instruction(
                        inst.offset, 0x61,
                        f"{all_insts[j].offset:04x}",
                    )
                    skip.add(i)
                    # chain-tracking: this wrapper PUSH2 (i) jumps to JUMPDEST (j)
                    _report_synthetic_jump(i, j)
                    break

    # -- fix existing jump targets ---------------------------------------
    all_insts = _full_fixup(old_insts, all_insts, orig_idx, skip)

    # -- re-fix wrapper targets after offset changes from fixup ----------
    for i in list(skip):
        if i >= len(all_insts):
            continue
        inst = all_insts[i]
        if inst.opcode != 0x61 or orig_idx[i] is not None:
            continue
        for j in range(i + 2, len(all_insts)):
            if all_insts[j].opcode == 0x5B and orig_idx[j] is None:
                all_insts[i] = Instruction(
                    inst.offset, 0x61,
                    f"{all_insts[j].offset:04x}",
                )
                break

    result = assemble(all_insts)
    return result, {"sel": selected, "pay": used_payloads}


# ---------------------------------------------------------------------------
# Public API: insert single-byte opcodes at instruction boundaries
# ---------------------------------------------------------------------------

def insert_single_opcodes(
    bytecode_hex: str,
    opcode_byte: int,
    num: int,
    record: Optional[dict] = None,
    focus_bytes: Optional[int] = None,
    protected_regions: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[str, dict]:
    """
    Insert *num* single-byte opcodes (e.g. JUMPDEST 0x5B) at instruction
    boundaries.  Existing jump targets are fixed afterwards.

    Args:
        opcode_byte:  the byte to insert (0x5B for JUMPDEST, etc.)
        num:          how many to insert
        focus_bytes:  if set, only insert within the first N bytes
    """
    bytecode_hex = normalize_hex(bytecode_hex)
    old_insts = disassemble(bytecode_hex)
    if not old_insts:
        return bytecode_hex, {"empty": True}

    if protected_regions is None:
        protected_regions = find_protected_regions(old_insts)

    boundaries = find_instruction_boundaries(old_insts, protected_regions)
    if focus_bytes is not None:
        boundaries = [b for b in boundaries if 1 <= b <= focus_bytes]
    else:
        boundaries = [b for b in boundaries if b >= 1]

    if not boundaries:
        return bytecode_hex, {"no_pos": True}

    off2idx = _offset_to_index_map(old_insts)

    if record is not None:
        sel_offsets = record["off"]
    else:
        n = min(num, len(boundaries))
        if n <= 0:
            return bytecode_hex, {"no_pos": True}
        # stratified sampling for even distribution
        bin_sz = max(1, len(boundaries) // n)
        sel_offsets = []
        for i in range(n):
            lo = i * bin_sz
            hi = min(lo + bin_sz, len(boundaries))
            if lo < hi:
                sel_offsets.append(boundaries[random.randint(lo, hi - 1)])
        sel_offsets = sorted(set(sel_offsets))

    sel_indices = sorted(
        {off2idx[o] for o in sel_offsets if o in off2idx},
        reverse=True,
    )

    all_insts = list(old_insts)
    orig_idx: List[Optional[int]] = list(range(len(old_insts)))

    for idx in sel_indices:
        new_inst = Instruction(0, opcode_byte)
        all_insts = all_insts[:idx] + [new_inst] + all_insts[idx:]
        orig_idx  = orig_idx[:idx]  + [None]     + orig_idx[idx:]

    skip = {i for i, o in enumerate(orig_idx) if o is None}
    all_insts = _full_fixup(old_insts, all_insts, orig_idx, skip)

    return assemble(all_insts), {"off": sel_offsets}


# ---------------------------------------------------------------------------
# Public API: insert multi-instruction sequences at instruction boundaries
# ---------------------------------------------------------------------------

def insert_instruction_sequences(
    bytecode_hex: str,
    sequences: List[str],
    record: Optional[dict] = None,
    protected_regions: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[str, dict]:
    """
    Insert stack-neutral instruction sequences at arbitrary instruction
    boundaries.  Used by FAKE_BRANCH for JUMPI links.

    Each sequence is a hex string representing one or more complete
    instructions (e.g. ``"600061abcd57"`` for PUSH1 00 PUSH2 ABCD JUMPI).

    Existing jump targets are fixed afterwards.
    """
    bytecode_hex = normalize_hex(bytecode_hex)
    old_insts = disassemble(bytecode_hex)
    if not old_insts:
        return bytecode_hex, {"empty": True}

    if protected_regions is None:
        protected_regions = find_protected_regions(old_insts)

    boundaries = find_instruction_boundaries(old_insts, protected_regions)
    boundaries = [b for b in boundaries if b >= 1]
    if not boundaries:
        return bytecode_hex, {"no_pos": True}

    off2idx = _offset_to_index_map(old_insts)
    avail = [off2idx[b] for b in boundaries if b in off2idx]

    if record is not None:
        sel_indices = record["idx"]
        used_seqs = record["seq"]
    else:
        n = min(len(sequences), len(avail))
        sel_indices = sorted(random.sample(avail, n), reverse=True)
        used_seqs = sequences[:n]

    all_insts = list(old_insts)
    orig_idx: List[Optional[int]] = list(range(len(old_insts)))

    for bi, idx in enumerate(sel_indices):
        seq_hex = used_seqs[bi] if bi < len(used_seqs) else used_seqs[-1]
        seq_insts = disassemble(seq_hex)
        tags = [None] * len(seq_insts)
        all_insts = all_insts[:idx] + seq_insts + all_insts[idx:]
        orig_idx  = orig_idx[:idx]  + tags      + orig_idx[idx:]

    skip = {i for i, o in enumerate(orig_idx) if o is None}
    all_insts = _full_fixup(old_insts, all_insts, orig_idx, skip)

    return assemble(all_insts), {"idx": sel_indices, "seq": used_seqs}


# ---------------------------------------------------------------------------
# Public API: fixup for code-rewrite transforms
# ---------------------------------------------------------------------------

def fixup_after_rewrite(
    old_insts: List[Instruction],
    new_insts: List[Instruction],
    orig_idx: List[Optional[int]],
    skip: Optional[Set[int]] = None,
) -> List[Instruction]:
    """
    After a code-rewrite transform that changes instruction sizes, recompute
    offsets and fix all PUSH+JUMP/JUMPI and CODECOPY targets.

    Args:
        old_insts:  original instruction list (before rewrite)
        new_insts:  modified instruction list
        orig_idx:   for each new instruction, its index in old_insts (None if new)
        skip:       indices in new_insts to skip during fixup
    """
    return _full_fixup(old_insts, new_insts, orig_idx, skip or set())


# ---------------------------------------------------------------------------
# Public API: composed fixup for multi-pass insertion
# ---------------------------------------------------------------------------

def replay_single_opcode_insertion(
    num_original: int,
    sel_offsets: List[int],
    off2idx: Dict[int, int],
) -> List[Optional[int]]:
    """
    Reconstruct orig_idx for a single-opcode insertion pass (e.g. JUMPDEST
    insertion) from the record, without re-running the full function.

    Returns orig_idx mapping post-insertion indices → original indices.
    """
    sel_indices = sorted(
        {off2idx[o] for o in sel_offsets if o in off2idx},
        reverse=True,
    )
    orig_idx: List[Optional[int]] = list(range(num_original))
    for idx in sel_indices:
        orig_idx.insert(idx, None)
    return orig_idx


def replay_sequence_insertion(
    num_old: int,
    sel_indices: List[int],
    seq_hexes: List[str],
) -> List[Optional[int]]:
    """
    Reconstruct orig_idx for an instruction-sequence insertion pass from the
    record, without re-running the full function.

    sel_indices must be in the same order as stored in the record (reverse-sorted).
    """
    orig_idx: List[Optional[int]] = list(range(num_old))
    for bi, idx in enumerate(sel_indices):
        seq_hex = seq_hexes[bi] if bi < len(seq_hexes) else seq_hexes[-1]
        n_seq = len(disassemble(seq_hex))
        orig_idx[idx:idx] = [None] * n_seq
    return orig_idx


def compose_orig_idx(
    idx_outer: List[Optional[int]],
    idx_inner: List[Optional[int]],
) -> List[Optional[int]]:
    """
    Compose two orig_idx mappings: final→intermediate (outer) then
    intermediate→original (inner).

    Returns final→original mapping.
    """
    composed: List[Optional[int]] = []
    for oi in idx_outer:
        if oi is None:
            composed.append(None)
        elif oi < len(idx_inner):
            composed.append(idx_inner[oi])
        else:
            composed.append(None)
    return composed


def fixup_with_original(
    original_insts: List[Instruction],
    final_insts: List[Instruction],
    composed_orig_idx: List[Optional[int]],
) -> List[Instruction]:
    """
    Run jump-target and CODECOPY fixup on *final_insts* using the truly
    original instruction list for target detection.

    This is the jump fixup for multi-pass insertion transforms (e.g. FAKE_BRANCH)
    where intermediate passes may insert JUMPDESTs that degrade detection
    accuracy.  By composing orig_idx chains and running detection on the
    unmodified original code, all jump targets are correctly identified.

    Also restores non-target PUSH values to their original operands.
    Intermediate fixup passes may have incorrectly remapped PUSHes whose
    values coincidentally matched fake JUMPDEST offsets inserted by
    earlier passes (e.g. step 1's fake JUMPDESTs creating collisions
    that step 2's fixup treats as jump targets).
    """
    skip = {i for i, oi in enumerate(composed_orig_idx) if oi is None}

    # Restore non-target PUSHes to their original opcode and operand.
    # Intermediate fixups may have incorrectly remapped PUSHes whose values
    # coincidentally matched fake JUMPDEST offsets from earlier passes.
    old_jp = _find_jump_push_indices(original_insts)
    old_cc = _find_codecopy_push_indices(original_insts)
    preserve = old_jp | old_cc
    for i in range(len(final_insts)):
        if i in skip:
            continue
        oi = composed_orig_idx[i] if i < len(composed_orig_idx) else None
        if oi is None or oi >= len(original_insts):
            continue
        orig = original_insts[oi]
        if _PS[orig.opcode] == 0:
            continue
        if oi not in preserve:
            # Not a jump/codecopy target — restore original opcode and operand
            final_insts[i] = Instruction(
                final_insts[i].offset, orig.opcode, orig.operand,
            )

    return _full_fixup(original_insts, final_insts, composed_orig_idx, skip)
