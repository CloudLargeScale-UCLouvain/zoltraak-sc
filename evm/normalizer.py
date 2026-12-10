"""Bytecode normalizer run before feature extraction (defender side, review A4/B2).

normalize(hex) repeats one round until the code stops changing (at most
MAX_ROUNDS rounds):

  1. Fold constant arithmetic (`PUSH a; PUSH b; ADD`, also MUL/SUB/AND/OR/XOR/NOT
     and SWAP between constants) into PUSHes of the same byte length (one PUSH, or PUSH32 plus `PUSHn 0; POP`
     filler for spans over 33 bytes), together
     with stack-neutral filler between the parts (`X; POP` with X a PUSH, DUP or
     side-effect-free read; JUMPI on a constant 0 condition; JUMPDEST). The
     fold_add counter counts the folded arithmetic ops. No offset
     moves, so this needs no jump fixup. A JUMPDEST is folded away only if the
     folded code has no unresolved jump and no jump to its offset (see _fold).
  2. analyse() the folded code (evm.jump_analysis). If the contract has a jump
     whose target is not resolved, or reads its own code in a way that cannot be
     bounded, the round stops here: no byte can move safely.
  3. Mark edits:
       - drop instructions analyse() never reaches;
       - `PUSH c; PUSH t; JUMPI` with constant c: drop all three if c == 0,
         else drop `PUSH c` and turn JUMPI into JUMP;
       - drop JUMPDESTs that no resolved jump targets;
       - drop `X; POP` when X pushes one value and has no side effect
         (PUSH, DUP, environment reads), nested pairs included;
       - shorten PUSHes with leading zero bytes.
  4. Re-emit and relocate jump-target and CODECOPY-offset PUSHes by instruction
     identity with the proof fixup's tracker (evm.proof_fixup._new_tracker).
  5. Verify by analysing the output: no unresolved jump, every reached output
     instruction comes from a reached input instruction, and every reached jump
     site reaches exactly the relocated copies of its input targets (an invalid
     target stays invalid), and every CODECOPY reads the same bytes as before.
     A round that fails is discarded.

Edits never move an instruction whose offset is observable (JumpAnalysis.protected)
or a code range copied at a fixed offset (copy_ranges): only code after the last
such anchor is edited. Bytes read by CODECOPY are never changed.
"""
from typing import Dict, List, Optional, Set, Tuple

from evm import proof_fixup
from evm.disassembler import Instruction, assemble, disassemble, normalize_hex, recompute_offsets
from evm.insertion import _StepCapture
from evm.jump_analysis import MAX_STACK, _is_push, _push_value, analyse

MAX_ROUNDS = 6
MAX_SPAN = 512          # longest byte span one fold may cover

# one value pushed, nothing popped, no side effect (PC excluded: its offset is protected)
_PRODUCERS = {0x30, 0x32, 0x33, 0x34, 0x36, 0x38, 0x3A, 0x3D, 0x41, 0x42, 0x43,
              0x44, 0x45, 0x46, 0x47, 0x48, 0x4A, 0x59, 0x5A}

# constant folding: a = top of stack, b = second (EVM order)
_BINOPS = {0x01: lambda a, b: a + b, 0x02: lambda a, b: a * b, 0x03: lambda a, b: a - b,
           0x16: lambda a, b: a & b, 0x17: lambda a, b: a | b, 0x18: lambda a, b: a ^ b}

RULES = ("fold_add", "unreachable", "const_jumpi", "untargeted_jumpdest",
         "push_pop", "push_shorten")


def _full_push(ins) -> bool:
    return _is_push(ins.opcode) and len(ins.operand) == 2 * (ins.opcode - 0x5F)


def _copied(an, insts) -> List[Tuple[int, int]]:
    """Byte ranges [start, end) the code reads with CODECOPY."""
    out = {(off, off + s) for off, s in an.copy_ranges if s}
    for p, sizes in an.copy_moved.items():
        out |= {(_push_value(insts[p]), _push_value(insts[p]) + s) for s in sizes if s}
    return sorted(out)


def _overlaps(ins, regions) -> bool:
    return any(ins.offset < e and s < ins.offset + ins.size for s, e in regions)


def _fold_span(insts, i, regions, keep) -> Tuple[Optional[int], int, int, Set[int]]:
    """(last index, value, ops folded, JUMPDEST offsets inside) of the longest
    span starting at insts[i] that leaves exactly one constant on the stack,
    folds at least one arithmetic op and is at most MAX_SPAN bytes; last index
    is None if there is none.

    The span is simulated on a local stack: PUSH, DUP and side-effect-free reads
    push, POP drops, SWAP permutes, ADD/MUL/SUB/AND/OR/XOR/NOT of constants fold,
    JUMPI on a constant 0 condition pops both and never jumps, and a JUMPDEST is
    skipped unless keep is None or holds its offset. Anything else ends the span."""
    best: Tuple[Optional[int], int, int, Set[int]] = (None, 0, 0, set())
    if not _full_push(insts[i]):
        return best
    st: List[Optional[int]] = []                     # constant, or None (unknown read)
    adds, start, jds = 0, insts[i].offset, set()
    for j in range(i, len(insts)):
        x, op = insts[j], insts[j].opcode
        if x.offset + x.size - start > MAX_SPAN or _overlaps(x, regions):
            break
        if _is_push(op):
            if not _full_push(x):
                break
            st.append(_push_value(x))
        elif op in _PRODUCERS:
            st.append(None)
        elif 0x80 <= op <= 0x8F and op - 0x7F <= len(st):
            st.append(st[0x7F - op])
        elif op == 0x50 and st:                      # POP
            st.pop()
        elif 0x90 <= op <= 0x9F and op - 0x8E <= len(st):
            n = op - 0x8F
            st[-1], st[-1 - n] = st[-1 - n], st[-1]
        elif op in _BINOPS and len(st) >= 2 and None not in st[-2:]:
            st[-2:] = [_BINOPS[op](st[-1], st[-2]) % (1 << 256)]
            adds += 1
        elif op == 0x19 and st and st[-1] is not None:
            st[-1] ^= (1 << 256) - 1
            adds += 1
        elif op == 0x57 and len(st) >= 2 and st[-2] == 0:
            del st[-2:]
        elif op == 0x5B and keep is not None and x.offset not in keep:
            jds.add(x.offset)
            continue                                 # a span does not end on a JUMPDEST
        else:
            break
        if not st:
            break
        size = x.offset + x.size - start
        if len(st) == 1 and st[0] is not None and adds and st[0] < 1 << (8 * _value_len(size)):
            best = (j, st[0], adds, set(jds))
    return best


def _value_len(size) -> int:
    """Operand bytes of the value PUSH that _same_length_push emits for `size`."""
    k = min(size - 1, 32)
    return k - 1 if size - 1 - k == 1 else k        # filler needs at least 2 bytes


def _same_length_push(offset, v, size) -> List[Instruction]:
    """PUSH v in exactly `size` bytes: one PUSH if size <= 33, else PUSH32 v
    followed by `PUSHn 0; POP` filler (removed by the push_pop rule once the
    jumps are resolved). v must fit in _value_len(size) bytes."""
    k = _value_len(size)
    assert v < 1 << (8 * k), (v, size)
    out = [Instruction(offset, 0x5F + k, f"{v:0{2 * k}x}")]
    rest = size - 1 - k
    while rest:
        n = min(rest, 34) - 2
        if rest - (n + 2) == 1:
            n -= 1
        out += [Instruction(offset, 0x5F + n, "00" * n), Instruction(offset, 0x50, "")]
        rest -= n + 2
    return out


def _fold_adds(insts, regions, keep) -> Tuple[List[Instruction], int, Set[int]]:
    """Same-length fold of constant arithmetic such as PUSH a; PUSH b; ADD
    (chains and stack-neutral filler between the parts included, see _fold_span).
    Also returns the offsets of the JUMPDESTs folded into a PUSH."""
    out: List[Instruction] = []
    n = i = 0
    gone: Set[int] = set()
    while i < len(insts):
        end, v, adds, jds = _fold_span(insts, i, regions, keep)
        if end is None:
            out.append(insts[i])
            i += 1
            continue
        out += _same_length_push(insts[i].offset, v, insts[end].offset + insts[end].size - insts[i].offset)
        n += adds
        gone |= jds
        i = end + 1
    return out, n, gone


def _fold(insts, regions):
    """(folded instructions, ADDs folded, analysis of the folded code or None).

    A JUMPDEST may be folded into a PUSH only if the folded code has no
    unresolved jump and no jump whose target value is that JUMPDEST's offset.
    Until the first jump to such a JUMPDEST, the input and the folded code run
    the same steps, so the folded code would make that jump too and the
    analysis would list its target."""
    keep: Optional[Set[int]] = set()
    while True:
        folded, nf, gone = _fold_adds(insts, regions, keep)
        if not nf:
            return insts, 0, None
        an = analyse(assemble(folded))
        if not gone:
            return folded, nf, an
        if an.unknown_jumps:
            keep = None                              # cannot check: fold no JUMPDEST
            continue
        hit = gone & {t for ts in an.site_targets.values() for t in ts}
        if not hit:
            return folded, nf, an
        keep |= hit


def _edits(an, insts, regions, counts) -> Tuple[Set[int], Dict[int, int], Dict[int, str]]:
    """(dropped indices, new opcodes, new operands) for one round."""
    limit = 0                                        # edits only at offsets >= limit
    for i in an.protected:
        limit = max(limit, insts[i].offset + insts[i].size)
    for off, s in an.copy_ranges:
        limit = max(limit, off + s)

    def editable(i):
        return insts[i].offset >= limit and not _overlaps(insts[i], regions)

    def fits(i, extra):                              # extra pushes cannot overflow the stack
        h = an.h_max.get(i)
        return h is not None and h + extra <= MAX_STACK

    jd_by_off = {x.offset: i for i, x in enumerate(insts) if x.opcode == 0x5B}
    drop: Set[int] = set()
    new_op: Dict[int, int] = {}
    new_operand: Dict[int, str] = {}

    for i in range(len(insts)):
        if i not in an.reached and editable(i):
            drop.add(i)
            counts["unreachable"] += 1

    for i, x in enumerate(insts):
        if (x.opcode != 0x57 or i < 2 or i not in an.reached or i in drop
                or not all(editable(k) for k in (i - 2, i - 1, i))
                or not _is_push(insts[i - 2].opcode) or not _is_push(insts[i - 1].opcode)
                or not fits(i - 2, 2)):
            continue
        if _push_value(insts[i - 2]) == 0:           # never taken: no effect at all
            drop |= {i - 2, i - 1, i}
            counts["const_jumpi"] += 1
        elif i - 1 in an.reloc:                      # always taken to a valid JUMPDEST
            drop.add(i - 2)
            new_op[i] = 0x56
            counts["const_jumpi"] += 1

    targeted = set()
    for vals in an.site_targets.values():
        targeted |= vals
    keep_jd = {jd_by_off[_push_value(insts[p])] for p in an.reloc if p not in drop}
    for i, x in enumerate(insts):
        if x.opcode != 0x5B:
            continue
        if i in keep_jd and i in drop:               # still the target of a kept PUSH
            drop.discard(i)
            counts["unreachable"] -= 1
        elif (i not in drop and x.offset not in targeted and i not in an.protected
              and i not in keep_jd and editable(i)):
            drop.add(i)
            counts["untargeted_jumpdest"] += 1

    stack: List[int] = []                            # kept indices; pairs X; POP cancel
    for i, x in enumerate(insts):
        if i in drop:
            continue
        if (x.opcode == 0x50 and stack and i in an.reached and editable(i)):
            j = stack[-1]
            y = insts[j].opcode
            ok = (_is_push(y) or y in _PRODUCERS
                  or (0x80 <= y <= 0x8F and an.h_min.get(j, 0) >= y - 0x7F))
            if (ok and j in an.reached and editable(j) and fits(j, 1)
                    and j not in an.reloc and j not in an.copy_moved):
                stack.pop()
                drop |= {i, j}
                counts["push_pop"] += 1
                continue
        stack.append(i)

    for i, x in enumerate(insts):
        if i in drop or not _full_push(x) or x.opcode == 0x60 or not editable(i):
            continue
        v = _push_value(x)
        k = max(1, (v.bit_length() + 7) // 8)
        if k < x.opcode - 0x5F:
            new_op[i] = 0x5F + k
            new_operand[i] = f"{v:0{2 * k}x}"
            counts["push_shorten"] += 1
    return drop, new_op, new_operand


def _targets(an, insts, by_off, site) -> Set:
    """Instruction indices a jump site can reach; 'bad' for a non-JUMPDEST.
    by_off maps offset -> index in insts."""
    out = set()
    for v in an.site_targets.get(site, ()):
        i = by_off.get(v)
        out.add(i if i is not None and insts[i].opcode == 0x5B else "bad")
    return out


def _padded(code: bytes, off: int, size: int) -> bytes:
    return code[off:off + size].ljust(size, b"\x00")


def _verify(an, code, insts, an2, out, out_insts, f2o) -> Optional[str]:
    if an2.unknown_jumps or an2.freeze_code:
        return "output has unresolved jumps or reads its own code"
    if any(f2o[f] not in an.reached for f in an2.reached):
        return "output reaches code the input never reached"
    o2f = {o: f for f, o in enumerate(f2o)}
    in_off = {x.offset: i for i, x in enumerate(insts)}
    out_off = {x.offset: i for i, x in enumerate(out_insts)}
    mapped_sites = set()
    for s in an.site_targets:
        if s not in o2f:
            return f"reached jump site {s} removed"
        f = o2f[s]
        mapped_sites.add(f)
        want = {t if t == "bad" else o2f.get(t, "gone") for t in _targets(an, insts, in_off, s)}
        if "gone" in want:
            return f"target of jump site {s} removed"
        if _targets(an2, out_insts, out_off, f) != want:
            return f"jump site {s} reaches different targets"
    if set(an2.site_targets) - mapped_sites:
        return "output has a reached jump site the input did not have"
    ib, ob = bytes.fromhex(code), bytes.fromhex(out)
    for off, size in an.copy_ranges:
        if _padded(ib, off, size) != _padded(ob, off, size):
            return f"CODECOPY range {off:#x}+{size} changed"
    for p, sizes in an.copy_moved.items():
        if p not in o2f:
            return f"CODECOPY offset push {p} removed"
        v, w = _push_value(insts[p]), _push_value(out_insts[o2f[p]])
        if any(_padded(ib, v, s) != _padded(ob, w, s) for s in sizes):
            return f"CODECOPY at push {p} copies different bytes"
    return None


def _round(code: str, counts, an0=None):
    """One round. Returns (code, status, analysis of the returned code or None);
    status is 'ok' or why the round stopped."""
    insts = disassemble(code)
    an0 = an0 or analyse(code)
    if an0.freeze_code:
        return code, "code_frozen", an0
    folded, nf, an = _fold(insts, _copied(an0, insts))
    if nf:
        code = assemble(folded)
        if an.freeze_code:                           # fold made an own-code read visible
            return assemble(insts), "code_frozen", an0
        counts["fold_add"] += nf
    else:
        an = an0
    if an.unknown_jumps:
        return code, "dests_frozen", an

    insts = disassemble(code)
    trial = dict.fromkeys(RULES, 0)
    drop, new_op, new_operand = _edits(an, insts, _copied(an, insts), trial)
    if not drop and not new_operand and not new_op:
        return code, "ok", an
    new_insts, f2o = [], []
    for i, x in enumerate(insts):
        if i not in drop:
            new_insts.append(Instruction(0, new_op.get(i, x.opcode), new_operand.get(i, x.operand)))
            f2o.append(i)
    new_insts = recompute_offsets(new_insts)

    proof_fixup._ANALYSES[code] = an                 # reuse this analysis in the tracker
    try:
        tr = proof_fixup._new_tracker(code)
        cap = _StepCapture()
        cap.orig_idx = f2o
        tr.step(cap, len(new_insts))
        out = tr.finalize(assemble(new_insts))
    finally:
        for cache in (proof_fixup._ANALYSES, proof_fixup._COPIES, proof_fixup._REGIONS):
            cache.pop(code, None)
    out_insts = disassemble(out)
    an2 = analyse(out)
    why = _verify(an, code, insts, an2, out, out_insts, f2o)
    if why is not None:
        return code, "verify_failed: " + why, an
    for r in RULES:
        counts[r] += trial[r]
    return out, "ok", an2


def normalize(bytecode_hex: str) -> Tuple[str, dict]:
    """Normalized bytecode and a report: status of the last round, edit counts
    per rule (summed over rounds), number of rounds, sizes."""
    code = normalize_hex(bytecode_hex)
    counts = dict.fromkeys(RULES, 0)
    status, rounds, an = "ok", 0, None
    for rounds in range(1, MAX_ROUNDS + 1):
        new, status, an = _round(code, counts, an)
        if new == code:
            break
        code = new
    return code, {"status": status, "rounds": rounds, "counts": counts,
                  "size_in": len(normalize_hex(bytecode_hex)) // 2, "size_out": len(code) // 2}
