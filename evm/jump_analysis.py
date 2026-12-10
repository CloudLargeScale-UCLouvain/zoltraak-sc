"""Whole-contract jump analysis with a per-transform proof check.

Goal: accept a transform only when we can PROVE that every jump in the
transformed code still reaches the relocated copy of its original target, and
that nothing else that depends on code offsets changed. Nothing is guessed:
where a jump target cannot be resolved statically, the code it could land on
is not allowed to move, and the transform is rejected instead.

Analysis (run once, on the clean original):
  Abstract interpretation over the control-flow graph, iterated to a fixed
  point. Each stack slot holds the set of PUSH instructions whose value it may
  carry, or UNKNOWN. DUP/SWAP/POP keep the set. AND with a constant mask that
  leaves every value below 2**16 unchanged keeps it too (a relocated target is
  < 24576, so the mask still leaves it unchanged). Every other operation, and
  every value read from memory, storage, calldata or the environment, is
  UNKNOWN. One entry stack is kept per calling context (up to MAX_STATES per
  block, then a sound merge). A JUMPI branch is followed only if it can be
  taken: the condition is a known constant, or a value tested earlier in the
  same block (x or ISZERO(x)) is then known zero / non-zero on each branch.
  A jump with an UNKNOWN target can reach any JUMPDEST, so all of them are
  analysed with an unknown stack.

What the analysis produces:
  reloc        PUSHes used only as jump targets whose value is a JUMPDEST
               offset. JumpTracker relocates these by instruction identity.
  protected    original instructions whose offset must not change: JUMPDESTs
               targeted by a PUSH that is also used otherwise, and reachable PC.
  bad_dests    constant jump targets that are not a JUMPDEST in the original:
               they must not become one in the transformed code.
  copy_moved   PUSHes used only as a CODECOPY source offset: they may change,
               as long as the bytes copied from the new offset are identical.
  copy_ranges  other CODECOPY (offset, size) with constant operands: those code
               bytes must be identical at the same offset.
  used         PUSHes whose value some instruction consumes. A PUSH nobody
               consumes (e.g. the return address of a function that never
               returns) cannot affect behaviour.
  unknown_jumps  jumps whose target is UNKNOWN. If any exist, the set of valid
               jump destinations must stay exactly the same (none moves, none
               is added).
  freeze_code  reasons why the contract reads its own code in a way that cannot
               be bounded (CODESIZE value used, CODECOPY with an unknown range,
               EXTCODE* on its own address). The code must not change at all.

check() verifies these on the FINAL code (not on what transforms report):
every original instruction survives in order (or is replaced by a rewrite in
VERIFIED_REWRITES), each relocated PUSH reaches its target's new offset
(counting an inserted `PUSH r ADD` split), every other consumed PUSH keeps its
value, and the constraints above hold. Code inserted by a transform is run
symbolically from every place it can be entered: it must have no side effects
and reach the next original instruction with the same stack.

Why the rejected cases cannot be decided instead: an UNKNOWN target is a
runtime value (loaded from storage or memory, or computed). Knowing which
JUMPDESTs it can equal means knowing its value on every execution, which is
undecidable in general. The analysis itself always terminates (finitely many
PUSHes, program points, and a bounded stack), so accept/reject is decidable.

Semantics are the current EVM (Cancun opcode set). Not covered here, by
design: gas (added code costs gas, so behaviour that depends on remaining gas
can differ) and other contracts observing this contract's code hash or size
(any change to the bytecode changes them). Both hold for every code
transformation and are part of the equivalence definition, not of this check.
"""
from typing import Dict, List, Optional, Set, Tuple

from evm.disassembler import disassemble, normalize_hex

UNKNOWN = None
SELF = -1        # origin marker: value produced by ADDRESS
CODESIZE = -2    # origin marker: value produced by CODESIZE
ZERO = -3        # value known to be 0
NONZERO = -4     # value known to be non-zero
MAX_STACK = 1024
MAX_STATES = 8192  # distinct entry stacks kept per block before they are merged
MASK16 = 0xFFFF

# (pops, pushes) for every defined non-PUSH/DUP/SWAP opcode (Cancun).
_ARITY: Dict[int, Tuple[int, int]] = {}
for _op in (0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0A, 0x0B,
            0x10, 0x11, 0x12, 0x13, 0x14, 0x16, 0x17, 0x18, 0x1A,
            0x1B, 0x1C, 0x1D, 0x20):
    _ARITY[_op] = (2, 1)
for _op in (0x08, 0x09):
    _ARITY[_op] = (3, 1)
for _op in (0x15, 0x19, 0x31, 0x35, 0x3B, 0x3F, 0x40, 0x49, 0x51, 0x54, 0x5C):
    _ARITY[_op] = (1, 1)
for _op in (0x30, 0x32, 0x33, 0x34, 0x36, 0x38, 0x3A, 0x3D, 0x41, 0x42, 0x43,
            0x44, 0x45, 0x46, 0x47, 0x48, 0x4A, 0x58, 0x59, 0x5A):
    _ARITY[_op] = (0, 1)
for _op in (0x37, 0x39, 0x3E, 0x5E):
    _ARITY[_op] = (3, 0)
_ARITY[0x3C] = (4, 0)
for _op in (0x52, 0x53, 0x55, 0x5D, 0xF3, 0xFD):
    _ARITY[_op] = (2, 0)
_ARITY[0x50] = (1, 0)
_ARITY[0xFF] = (1, 0)
for _op in range(0xA0, 0xA5):
    _ARITY[_op] = (2 + _op - 0xA0, 0)
_ARITY[0xF0] = (3, 1)
_ARITY[0xF5] = (4, 1)
_ARITY[0xF1] = (7, 1)
_ARITY[0xF2] = (7, 1)
_ARITY[0xF4] = (6, 1)
_ARITY[0xFA] = (6, 1)
_ARITY[0x5B] = (0, 0)

_TERMINAL = {0x00, 0xF3, 0xFD, 0xFE, 0xFF}


def _is_push(op: int) -> bool:
    return 0x5F <= op <= 0x7F       # PUSH0 .. PUSH32


def _push_value(ins) -> int:
    """Value a PUSHn leaves on the stack (a truncated operand is zero-padded)."""
    n = ins.opcode - 0x5F
    op = ins.operand or ""
    return int(op.ljust(2 * n, "0"), 16) if n else 0


def _join_val(a, b):
    if a is UNKNOWN or b is UNKNOWN:
        return UNKNOWN
    return a | b


def _join_state(a, b):
    """State = (slots tuple, top last; exact). exact=False means every slot
    below the listed ones is UNKNOWN."""
    if a is None:
        return b
    sa, ea = a
    sb, eb = b
    if ea and eb and len(sa) == len(sb):
        return tuple(_join_val(x, y) for x, y in zip(sa, sb)), True
    n = min(len(sa), len(sb))
    return tuple(_join_val(x, y) for x, y in
                 zip(sa[len(sa) - n:], sb[len(sb) - n:])), False


class JumpAnalysis:
    """Result of analyse(); see the module docstring for the fields."""

    def __init__(self):
        self.reloc: Set[int] = set()
        self.protected: Set[int] = set()
        self.bad_dests: Set[int] = set()
        self.copy_ranges: Set[Tuple[int, int]] = set()
        self.copy_moved: Dict[int, Set[int]] = {}   # CODECOPY offset push -> sizes
        self.used: Set[int] = set()                 # pushes whose value some instruction consumes
        self.reached: Set[int] = set()              # instructions the analysis can reach
        self.h_min: Dict[int, int] = {}             # lower bound on stack height before i
        self.h_max: Dict[int, Optional[int]] = {}   # upper bound, None if unknown
        self.site_targets: Dict[int, Set[int]] = {}  # jump site -> target values allowed
        self.unknown_jumps: Set[int] = set()
        self.freeze_code: Set[str] = set()
        self.ext_unknown_addr = 0      # EXTCODE* on an address we cannot bound
        self.delegatecalls = 0         # DELEGATECALL/CALLCODE sites (reported)
        self.n_jumps = 0

    @property
    def freeze_dests(self) -> bool:
        return bool(self.unknown_jumps)

    def category(self) -> str:
        if self.freeze_code:
            return "code_frozen"
        if self.unknown_jumps:
            return "dests_frozen"
        if self.protected:
            return "partly_protected"
        return "free"


class _Local:
    """A value computed inside the block being simulated.

    Object identity is exact within one simulation of one block, so a JUMPI
    can refine every stack copy of the value its condition tests. Locals are
    turned into UNKNOWN when the stack is passed to the next block, so no fact
    survives into another block (or another loop iteration)."""
    __slots__ = ("root", "neg")

    def __init__(self, root=None, neg=False):
        self.root = self if root is None else root
        self.neg = neg              # value == ISZERO(root) if neg else root (as truth value)


def _truth(v, pushval):
    """True / False if v is non-zero / zero on every path, else None."""
    if v is UNKNOWN or isinstance(v, _Local):
        return None
    vals = set()
    for o in v:
        if o >= 0:
            vals.add(pushval[o] != 0)
        elif o == ZERO:
            vals.add(False)
        else:                       # NONZERO, SELF (an address), CODESIZE (> 0)
            vals.add(True)
    return vals.pop() if len(vals) == 1 else None


def _refine(st, cond, taken):
    """Stack after a JUMPI whose condition `cond` took branch `taken`: every
    copy of the tested value (and of its ISZERO) becomes ZERO or NONZERO."""
    if not isinstance(cond, _Local):
        return st
    root = cond.root
    root_nonzero = taken != cond.neg
    out = []
    for s in st:
        if isinstance(s, _Local) and s.root is root:
            out.append(frozenset((NONZERO,)) if root_nonzero != s.neg
                       else frozenset((ZERO,)))
        else:
            out.append(s)
    return out


def _export(st):
    return tuple(UNKNOWN if isinstance(s, _Local) else s for s in st)


def _consts(v):
    return v is not UNKNOWN and not isinstance(v, _Local)


def analyse(bytecode_hex: str) -> JumpAnalysis:
    insts = disassemble(normalize_hex(bytecode_hex))
    n = len(insts)
    jd_by_off = {ins.offset: i for i, ins in enumerate(insts) if ins.opcode == 0x5B}
    pushval = {i: _push_value(ins) for i, ins in enumerate(insts) if _is_push(ins.opcode)}

    res = JumpAnalysis()
    uses: Dict[int, Set[str]] = {}          # push index -> {"J", "D"}
    pc_reached: Set[int] = set()
    copy_sizes: Dict[int, Set[int]] = {}    # CODECOPY offset push -> sizes copied
    # One entry stack per calling context: merging stacks of different depth
    # would drop the callers' own return addresses. Beyond MAX_STATES distinct
    # stacks a block falls back to one merged (sound, less precise) stack.
    states: Dict[int, set] = {}
    merged: Dict[int, tuple] = {}
    work: List[tuple] = []
    all_dests_seeded = False

    def propagate(i, state):
        if i >= n:
            return
        if i in merged:
            new = _join_state(merged[i], state)
            if new != merged[i]:
                merged[i] = new
                work.append((i, new))
            return
        seen = states.setdefault(i, set())
        if state in seen:
            return
        seen.add(state)
        if len(seen) > MAX_STATES:
            m = None
            for x in seen:
                m = _join_state(m, x)
            merged[i] = m
            del states[i]
            work.append((i, m))
        else:
            work.append((i, state))

    def data(v):
        if not _consts(v):
            return
        for o in v:
            if o >= 0:
                uses.setdefault(o, set()).add("D")
            elif o == CODESIZE:
                res.freeze_code.add("CODESIZE value used")

    def targets(v, site):
        """JUMPDEST indices a jump with target value v can reach."""
        nonlocal all_dests_seeded
        if not _consts(v) or any(o < 0 for o in v):
            res.unknown_jumps.add(site)
            if not all_dests_seeded:
                all_dests_seeded = True
                for j in jd_by_off.values():
                    propagate(j, ((), False))
            return []
        out = []
        res.site_targets.setdefault(site, set()).update(pushval[o] for o in v)
        for o in v:
            uses.setdefault(o, set()).add("J")
            j = jd_by_off.get(pushval[o])
            if j is None:
                res.bad_dests.add(pushval[o])
            else:
                out.append(j)
        return out

    propagate(0, ((), True))
    while work:
        start, (slots, exact) = work.pop()
        st = list(slots)

        def need(k):
            if len(st) >= k:
                return True
            if exact:
                return False                # concrete stack underflow: execution halts
            st[:0] = [UNKNOWN] * (k - len(st))
            return True

        i = start
        while i < n:
            ins = insts[i]
            op = ins.opcode
            res.reached.add(i)
            h = len(st)
            res.h_min[i] = min(res.h_min.get(i, h), h)
            if exact and res.h_max.get(i, 0) is not None:
                res.h_max[i] = max(res.h_max.get(i, 0), h)
            elif not exact:
                res.h_max[i] = None
            if op == 0x5B and i != start:   # fall into the next block
                propagate(i, (_export(st), exact))
                break
            if _is_push(op):
                st.append(frozenset((i,)))
            elif 0x80 <= op <= 0x8F:        # DUPn
                d = op - 0x7F
                if not need(d):
                    break
                st.append(st[-d])
            elif 0x90 <= op <= 0x9F:        # SWAPn
                d = op - 0x8F
                if not need(d + 1):
                    break
                st[-1], st[-1 - d] = st[-1 - d], st[-1]
            elif op == 0x50:                # POP: dropping a value is not a use
                if not need(1):
                    break
                st.pop()
            elif op == 0x56:                # JUMP
                if not need(1):
                    break
                res.n_jumps += 1
                t = st.pop()
                for j in targets(t, i):
                    propagate(j, (_export(st), exact))
                break
            elif op == 0x57:                # JUMPI: follow only branches that can be taken
                if not need(2):
                    break
                res.n_jumps += 1
                t = st.pop()
                c = st.pop()
                data(c)
                tv = _truth(c, pushval)
                if tv is not False:
                    jst = (_export(_refine(st, c, True)), exact)
                    for j in targets(t, i):
                        propagate(j, jst)
                if tv is not True:
                    propagate(i + 1, (_export(_refine(st, c, False)), exact))
                break
            elif op == 0x15:                # ISZERO
                if not need(1):
                    break
                v = st.pop()
                data(v)
                if isinstance(v, _Local):
                    st.append(_Local(v.root, not v.neg))
                else:
                    tv = _truth(v, pushval)
                    st.append(_Local() if tv is None else
                              frozenset((ZERO,)) if tv else frozenset((NONZERO,)))
            elif op == 0x16:                # AND: identity mask keeps the origin
                if not need(2):
                    break
                a, b = st.pop(), st.pop()
                keep = None
                for x, m in ((a, b), (b, a)):
                    if (_consts(x) and _consts(m)
                            and all(o >= 0 and pushval[o] <= MASK16 for o in x)
                            and all(o >= 0 and pushval[o] & MASK16 == MASK16 for o in m)):
                        keep, mask = x, m
                        break
                if keep is None:
                    data(a)
                    data(b)
                    st.append(_Local())
                else:
                    data(mask)
                    st.append(keep)
            elif op == 0x30:                # ADDRESS
                st.append(frozenset((SELF,)))
            elif op == 0x38:                # CODESIZE
                st.append(frozenset((CODESIZE,)))
            elif op == 0x58:                # PC: its value is its own offset
                pc_reached.add(i)
                st.append(_Local())
            elif op == 0x39:                # CODECOPY(dest, offset, size)
                if not need(3):
                    break
                dest, off, size = st.pop(), st.pop(), st.pop()
                data(dest)
                if _consts(off) and off == frozenset((CODESIZE,)):
                    data(size)              # reads past the end: zeros before and after
                elif (_consts(off) and _consts(size)
                      and all(o >= 0 for o in off) and all(o >= 0 for o in size)):
                    data(size)
                    for o in off:           # offset may move with the data it points to
                        uses.setdefault(o, set()).add("C")
                        copy_sizes.setdefault(o, set()).update(pushval[s] for s in size)
                else:
                    res.freeze_code.add("CODECOPY with unknown range")
                    data(off)
                    data(size)
            elif op in (0x3B, 0x3F, 0x3C):  # EXTCODESIZE / EXTCODEHASH / EXTCODECOPY
                pops = _ARITY[op][0]
                if not need(pops):
                    break
                addr = st.pop()
                if not _consts(addr):
                    res.ext_unknown_addr += 1
                elif SELF in addr:
                    res.freeze_code.add("reads its own code via EXTCODE*")
                data(addr)
                for _ in range(pops - 1):
                    data(st.pop())
                if op != 0x3C:
                    st.append(_Local())
            elif op in _TERMINAL:
                pops = _ARITY.get(op, (0, 0))[0]
                if need(pops):
                    for _ in range(pops):
                        data(st.pop())
                break
            elif op in _ARITY:
                if op in (0xF2, 0xF4):
                    res.delegatecalls += 1
                pops, pushes = _ARITY[op]
                if not need(pops):
                    break
                for _ in range(pops):
                    data(st.pop())
                st.extend(_Local() for _ in range(pushes))
            else:                           # undefined opcode: INVALID
                break
            if len(st) > MAX_STACK:
                break                       # concrete stack overflow: execution halts
            i += 1

    for p, u in uses.items():
        if "C" in u:
            if u == {"C"}:
                res.copy_moved[p] = copy_sizes[p]
            else:                           # value also used otherwise: must not change
                res.copy_ranges.update((pushval[p], s) for s in copy_sizes[p])
        if "J" not in u:
            continue
        v = pushval[p]
        j = jd_by_off.get(v)
        if j is None:
            res.bad_dests.add(v)
        elif "D" in u or "C" in u:
            res.protected.add(j)
        else:
            res.reloc.add(p)
    res.protected |= pc_reached
    res.used = set(uses)
    return res




# ---------------------------------------------------------------------------
# check(): verify a transformed bytecode against the analysis of its original
# ---------------------------------------------------------------------------

M256 = 1 << 256


class _Reject(Exception):
    pass


class _Sym:
    """Symbolic word: c + sum(coeff * atom) mod 2**256. Atom ids: negative =
    stack slot below the inserted code (-1 is the first one), positive = the
    opaque result of a non-linear operation, 0 = wildcard (any value)."""
    __slots__ = ("c", "t")

    def __init__(self, c=0, t=()):
        self.c = c % M256
        self.t = t

    def __eq__(self, o):
        return isinstance(o, _Sym) and self.c == o.c and self.t == o.t

    def const(self):
        return None if self.t else self.c


def _lin(a, b, k):
    """a + k*b"""
    d = dict(a.t)
    for x, v in b.t:
        d[x] = (d.get(x, 0) + k * v) % M256
    return _Sym(a.c + k * b.c, tuple(sorted((x, v) for x, v in d.items() if v)))


WILDCARD = _Sym(0, ((0, 1),))


def _signed(x):
    return x - M256 if x >> 255 else x


# concrete semantics of pure binary ops; a is the top of the stack
_BIN = {
    0x02: lambda a, b: a * b, 0x04: lambda a, b: a // b if b else 0,
    0x06: lambda a, b: a % b if b else 0, 0x0A: lambda a, b: pow(a, b, M256),
    0x10: lambda a, b: int(a < b), 0x11: lambda a, b: int(a > b),
    0x12: lambda a, b: int(_signed(a) < _signed(b)),
    0x13: lambda a, b: int(_signed(a) > _signed(b)), 0x14: lambda a, b: int(a == b),
    0x16: lambda a, b: a & b, 0x17: lambda a, b: a | b, 0x18: lambda a, b: a ^ b,
    0x1A: lambda a, b: (b >> (248 - 8 * a)) & 0xFF if a < 32 else 0,
    0x1B: lambda a, b: b << a if a < 256 else 0, 0x1C: lambda a, b: b >> a if a < 256 else 0,
}
# pure reads that leave one value and change nothing
_PURE_READ = {0x30, 0x32, 0x33, 0x34, 0x36, 0x38, 0x3A, 0x3D, 0x41, 0x42, 0x43,
              0x44, 0x45, 0x46, 0x47, 0x48, 0x4A, 0x59, 0x5A}


class _Stack:
    """Stack of _Sym over the real stack below it. `floor` = how many slots
    below the listed items are guaranteed to exist; reading deeper would be a
    stack underflow in the real execution."""

    def __init__(self, items, floor):
        self.items = list(items)
        self.depth = 0          # base slots pulled into items so far
        self.floor = floor
        self.peak = len(self.items)

    def need(self, n):
        while len(self.items) < n:
            if self.depth >= self.floor:
                raise _Reject("inserted code may underflow the stack")
            self.depth += 1
            self.items.insert(0, _Sym(0, ((-self.depth, 1),)))

    def pop(self):
        self.need(1)
        return self.items.pop()

    def push(self, v):
        self.items.append(v)
        self.peak = max(self.peak, len(self.items) - self.depth)

    def view(self, depth):
        return [_Sym(0, ((-d, 1),)) for d in range(depth, self.depth, -1)] + self.items


def _step(ins, st: _Stack, fresh):
    """Execute one side-effect-free instruction on st. Returns ('jump', target),
    ('jumpi', target, cond) for control flow, else None."""
    op = ins.opcode
    if _is_push(op):
        st.push(_Sym(_push_value(ins)))
    elif 0x80 <= op <= 0x8F:
        st.need(op - 0x7F)
        st.push(st.items[-(op - 0x7F)])
    elif 0x90 <= op <= 0x9F:
        d = op - 0x8F
        st.need(d + 1)
        st.items[-1], st.items[-1 - d] = st.items[-1 - d], st.items[-1]
    elif op == 0x50:
        st.pop()
    elif op == 0x5B:
        pass
    elif op == 0x56:
        return ("jump", st.pop())
    elif op == 0x57:
        t = st.pop()
        return ("jumpi", t, st.pop())
    elif op == 0x58:
        st.push(_Sym(ins.offset))
    elif op in _PURE_READ:
        st.push(_Sym(0, ((next(fresh), 1),)))
    elif op == 0x01:
        a, b = st.pop(), st.pop()
        st.push(_lin(a, b, 1))
    elif op == 0x03:
        a, b = st.pop(), st.pop()
        st.push(_lin(a, b, -1))
    elif op == 0x19:                                     # NOT x = -x - 1
        a = st.pop()
        st.push(_lin(_Sym(M256 - 1), a, -1))
    elif op == 0x15:
        a = st.pop()
        c = a.const()
        st.push(_Sym(int(c == 0)) if c is not None else _Sym(0, ((next(fresh), 1),)))
    elif op in _BIN:
        a, b = st.pop(), st.pop()
        ca, cb = a.const(), b.const()
        if ca is not None and cb is not None:
            st.push(_Sym(_BIN[op](ca, cb)))
        elif op == 0x02 and (ca is not None or cb is not None):
            k, x = (ca, b) if ca is not None else (cb, a)
            st.push(_lin(_Sym(), x, k))
        else:
            st.push(_Sym(0, ((next(fresh), 1),)))
    else:
        raise _Reject(f"inserted opcode {op:#04x} is not side-effect free")
    return None


def _run_inserted(fi, f2o, off2i, pc, stop, st, fresh, limit=20000):
    """Execute inserted code from final index pc until the first original
    instruction; that instruction must be `stop` (len(fi) = implicit STOP)."""
    for _ in range(limit):
        if pc == stop:
            return
        if pc >= len(fi) or f2o[pc] is not None:
            raise _Reject("inserted code continues at the wrong instruction")
        r = _step(fi[pc], st, fresh)
        if r is None:
            pc += 1
            continue
        if r[0] == "jumpi":
            c = r[2].const()
            if c is None:
                raise _Reject("inserted JUMPI depends on runtime data")
            if not c:
                pc += 1
                continue
        t = r[1].const()
        j = off2i.get(t) if t is not None else None
        if j is None or fi[j].opcode != 0x5B:
            raise _Reject("inserted jump to a non-JUMPDEST")
        pc = j
    raise _Reject("inserted code does not terminate within the step limit")


def _falls_through(op: int) -> bool:
    """True if execution can continue with the next instruction after op."""
    if op == 0x56 or op in _TERMINAL:
        return False
    return op == 0x57 or _is_push(op) or 0x80 <= op <= 0x9F or op in _ARITY


def check(an: JumpAnalysis, original_hex: str, final_hex: str,
          f2o: List[Optional[int]]) -> Optional[str]:
    """Return None if final_hex provably behaves like the original (modulo gas
    and code identity), else the first obligation that fails. Checks the final
    code itself, not what the transforms or the tracker report about it.

    f2o: final instruction index -> original instruction index (None if inserted).
    """
    try:
        _check(an, original_hex, final_hex, f2o)
        return None
    except _Reject as e:
        return str(e)


def _check(an, original_hex, final_hex, f2o):
    oi = disassemble(normalize_hex(original_hex))
    fi = disassemble(normalize_hex(final_hex))
    if len(fi) != len(f2o):
        raise _Reject("instruction map does not match final code")
    o2f = {o: f for f, o in enumerate(f2o) if o is not None}
    if len(o2f) != sum(1 for o in f2o if o is not None):
        raise _Reject("original instruction duplicated")
    present = sorted(o2f)
    for a, b in zip(present, present[1:]):
        if o2f[a] >= o2f[b]:
            raise _Reject("original instructions reordered")
    for o in present:
        x, y = oi[o].opcode, fi[o2f[o]].opcode
        if x != y and not (_is_push(x) and _is_push(y)):
            raise _Reject(f"original instruction {o} changed opcode")

    ob = bytes.fromhex(normalize_hex(original_hex))
    fb = bytes.fromhex(normalize_hex(final_hex))
    if an.freeze_code:
        if fb != ob:
            raise _Reject("code frozen: " + sorted(an.freeze_code)[0])
        return

    for i in an.protected:
        f = o2f.get(i)
        if f is None or fi[f].offset != oi[i].offset:
            raise _Reject(f"protected instruction {i} moved")

    jd_by_off = {ins.offset: i for i, ins in enumerate(oi) if ins.opcode == 0x5B}
    final_dests = {ins.offset for ins in fi if ins.opcode == 0x5B}
    for v in an.bad_dests:
        if v in final_dests:
            raise _Reject(f"invalid jump target {v:#x} became a JUMPDEST")
    if an.unknown_jumps:
        for f, ins in enumerate(fi):
            if ins.opcode == 0x5B and (f2o[f] is None or oi[f2o[f]].offset != ins.offset):
                raise _Reject("jump destinations changed (contract has unresolved jumps)")
        if len(final_dests) != len(jd_by_off):
            raise _Reject("jump destinations changed (contract has unresolved jumps)")
    for off, size in an.copy_ranges:
        if _padded(ob, off, size) != _padded(fb, off, size):
            raise _Reject(f"CODECOPY range {off:#x}+{size} changed")

    # Every stretch of final code that execution can enter from a reachable
    # original instruction must, by the time it reaches the next original
    # instruction, leave exactly the stack the original code would.
    off2i = {ins.offset: k for k, ins in enumerate(fi)}
    counter = iter(range(1, 1 << 62))
    starts = [None] + [o for o in present if o in an.reached]
    for o in starts:
        if o is not None and not _falls_through(oi[o].opcode):
            continue                                     # execution never continues past o
        first = 0 if o is None else o + 1                # next original instruction
        nxt = first
        while nxt < len(oi) and nxt not in o2f:
            nxt += 1
        if o is None and nxt == first and o2f.get(first) == 0:
            continue                                     # nothing inserted at the start
        stop = o2f[nxt] if nxt < len(oi) else len(fi)
        start = 0 if o is None else o2f[o] + 1

        explicit, required = [], None
        if o is not None and _is_push(oi[o].opcode):
            explicit = [_Sym(_push_value(fi[o2f[o]]))]
            if o in an.reloc:
                t = o2f.get(jd_by_off[_push_value(oi[o])])
                if t is None:
                    raise _Reject(f"jump target of push {o} removed")
                required = _Sym(fi[t].offset)
            elif o in an.copy_moved or o not in an.used:
                required = WILDCARD
            else:
                required = _Sym(_push_value(oi[o]))
        if o is None:
            floor, hmax = 0, 0
        elif first < len(oi) and first in an.h_min:
            floor = an.h_min[first] - len(explicit)
            hmax = an.h_max.get(first)
        else:
            floor, hmax = 0, None

        run = _Stack(explicit, floor)
        _run_inserted(fi, f2o, off2i, start, stop, run, counter)
        if run.peak > len(explicit) and (hmax is None or hmax - len(explicit) + run.peak > MAX_STACK):
            raise _Reject("inserted code may overflow the stack")

        exp = _Stack([required] if required is not None else [], floor)
        for m in range(first, nxt):                      # originals replaced in this stretch
            if oi[m].opcode in (0x56, 0x57, 0x5B) or oi[m].opcode in _TERMINAL:
                raise _Reject(f"original instruction {m} removed")
            try:
                if _step(oi[m], exp, counter) is not None:
                    raise _Reject(f"original instruction {m} removed")
            except _Reject:
                raise _Reject(f"original instruction {m} removed without a provable rewrite")
        depth = max(run.depth, exp.depth)
        got, want = run.view(depth), exp.view(depth)
        if len(got) != len(want):
            raise _Reject(f"inserted code after instruction {o} changes the stack height")
        for g, w in zip(got, want):
            if w == WILDCARD:
                if o in an.copy_moved:
                    c = g.const()
                    if c is None or any(_padded(ob, _push_value(oi[o]), s) != _padded(fb, c, s)
                                        for s in an.copy_moved[o]):
                        raise _Reject(f"CODECOPY at push {o} copies different bytes")
            elif g != w:
                if o is not None and o in an.reloc:
                    raise _Reject(f"relocated push {o} does not reach its target")
                raise _Reject(f"inserted code after instruction {o} changes a stack value")


def _padded(code: bytes, off: int, size: int) -> bytes:
    chunk = code[off:off + size]
    return chunk + b"\x00" * (size - len(chunk))
