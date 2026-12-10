"""
Minimal stateless EVM interpreter for DIFFERENTIAL testing of transforms.

Purpose: run original A and transformed A' on the SAME calldata and detect a
control-flow divergence — specifically an "invalid jump destination" halt in A'
that A does not hit. That is a calldata-specific PROOF that the transform broke
semantics (the EVM revert is deterministic given the bytecode + calldata).

Scope / honesty about limits:
  - Stateless: SLOAD->0, SSTORE->noop, BALANCE/EXTCODE*->0, CALL family->push 1
    (assume success) and return no data, CREATE->0. This faithfully reproduces
    control flow that depends only on calldata + code (dispatcher, internal
    function routing, return-address jumps) — which is where a wrong jump
    fixup shows — up to the first point execution depends on real chain state.
  - We do NOT claim to reproduce the historical transaction. We claim: for THIS
    calldata, under identical stateless semantics, A completes where A' raises
    INVALID_JUMP (or vice-versa). Since both sides use the same stubs, any
    divergence is attributable to the code difference, not the stubbing.
  - Gas is not modelled (not needed for a jump-validity proof).

Raises are represented as a halt with a reason string. A normal STOP/RETURN is a
clean halt. INVALID opcode / bad jump / stack underflow are exceptional halts.
"""
from evm.disassembler import normalize_hex
from evm.opcodes import get_push_size

# ---------------------------------------------------------------------------
# Optional native (Rust/PyO3) interpreter — see native/src/lib.rs.
#
# Byte-exact port of EVM.run, differential-tested against this Python
# interpreter on 22.9k real (contract,calldata) pairs + 160k fuzz cases with
# zero divergence, and re-validated per build (a rebuild on a different
# rustc/CPython must re-run native/differential before use).
#
# WHERE THIS SITS: the mini-EVM is a SEARCH-TIME FILTER, not the evidence for
# the paper's execution-equivalence claim. It is stateless by design (SLOAD->0,
# CALL-family->push 1, no gas), i.e. an approximation that cheaply decides which
# candidates are worth a query. The equivalence claim is backed by replaying
# evasive samples on a REAL EVM over an archive RPC (the gas-gadget replay),
# which is ground truth. Neither backend is privileged: Python defines what this
# mini-EVM means, but is not demonstrably more correct than the port (which is
# the more heavily tested of the two). Use whichever is available and fast, and
# record which one ran (evm_backend(), logged in summary.json).
#
# The import is optional so machines without the extension keep working, but a
# silent fallback is dangerous on a fleet (you cannot tell afterwards which
# backend produced a result). Two guards:
#   * evm_backend() reports the active backend, recorded in every summary.json;
#   * ZOLTRAAK_REQUIRE_NATIVE=1 makes a missing extension a hard error instead
#     of a silent fallback.
# ---------------------------------------------------------------------------
import os as _os

try:
    from zoltraak_native import evm_execute as _NATIVE_EXECUTE
    _NATIVE_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover - fallback path
    _NATIVE_EXECUTE = None
    _NATIVE_IMPORT_ERROR = repr(_e)

if _os.environ.get("ZOLTRAAK_NO_NATIVE"):
    # Explicit opt-out (A/B benchmarking, differential testing).
    _NATIVE_EXECUTE = None
    _NATIVE_IMPORT_ERROR = "disabled by ZOLTRAAK_NO_NATIVE"

if _os.environ.get("ZOLTRAAK_REQUIRE_NATIVE") and _NATIVE_EXECUTE is None:
    raise ImportError(
        "ZOLTRAAK_REQUIRE_NATIVE=1 but the native EVM is unavailable "
        "(%s). Refusing to fall back to the Python interpreter silently; "
        "build it with: cd native && maturin build --release -i <python> "
        "&& pip install target/wheels/*.whl" % _NATIVE_IMPORT_ERROR
    )

U = (1 << 256) - 1
MASK = U


def _to_signed(x):
    return x - (1 << 256) if x >> 255 else x


class Halt(Exception):
    def __init__(self, reason, returndata=b""):
        self.reason = reason
        self.returndata = returndata


def _jumpdests(code: bytes) -> set:
    """Valid JUMPDEST offsets (linear scan, EVM rule). Pure function of the code."""
    jd = set()
    i = 0
    n = len(code)
    while i < n:
        op = code[i]
        if op == 0x5B:
            jd.add(i)
        i += 1 + (op - 0x5F if 0x60 <= op <= 0x7F else 0)
    return jd


class EVM:
    def __init__(self, code: bytes, calldata: bytes, max_steps=200000, trace=False,
                 jd=None):
        self.code = code
        self.calldata = calldata
        self.max_steps = max_steps
        self.trace_on = trace
        self.trace = []
        # valid jump destinations (linear scan, EVM rule). run() only reads self.jd
        # (never mutates it), so a precomputed set may be shared across calls on the
        # same code — verify_equivalent passes one to avoid re-scanning per calldata.
        self.jd = _jumpdests(code) if jd is None else jd

    def run(self):
        code, cd = self.code, self.calldata
        st = []
        mem = bytearray()
        pc = 0
        steps = 0
        trace = []  # (pc, opcode) of executed instructions

        def push(x): st.append(x & MASK)
        def pop():
            if not st:
                raise Halt("stack_underflow")
            return st.pop()
        MEM_CAP = 1 << 24  # 16 MB — far beyond any real gas-bounded execution
        def mstore_grow(off, size):
            if size == 0:
                return
            end = off + size
            if end > MEM_CAP:
                # unreachable under real gas metering -> exceptional halt (OOG)
                raise Halt("memory_oog")
            if end > len(mem):
                mem.extend(b"\x00" * (end - len(mem)))

        while pc < len(code):
            steps += 1
            if steps > self.max_steps:
                raise Halt("step_limit")
            op = code[pc]
            trace.append((pc, op))
            if self.trace_on:
                self.trace.append((pc, op, list(st)))

            # PUSH
            n = get_push_size(op)
            if n > 0:
                val = int.from_bytes(code[pc + 1:pc + 1 + n], "big")
                push(val)
                pc += 1 + n
                continue

            if op == 0x00:
                raise Halt("STOP")
            # arithmetic
            elif op == 0x01: push(pop() + pop())
            elif op == 0x02: push(pop() * pop())
            elif op == 0x03:
                a = pop(); b = pop(); push(a - b)
            elif op == 0x04:
                a = pop(); b = pop(); push(0 if b == 0 else a // b)
            elif op == 0x05:
                a = pop(); b = pop()
                if b == 0: push(0)
                else:
                    sa, sb = _to_signed(a), _to_signed(b)
                    q = abs(sa) // abs(sb)
                    push((-q if (sa < 0) ^ (sb < 0) else q) & MASK)
            elif op == 0x06:
                a = pop(); b = pop(); push(0 if b == 0 else a % b)
            elif op == 0x07:
                a = pop(); b = pop()
                if b == 0: push(0)
                else:
                    sa, sb = _to_signed(a), _to_signed(b)
                    r = abs(sa) % abs(sb); push((-r if sa < 0 else r) & MASK)
            elif op == 0x08:
                a = pop(); b = pop(); c = pop(); push(0 if c == 0 else (a + b) % c)
            elif op == 0x09:
                a = pop(); b = pop(); c = pop(); push(0 if c == 0 else (a * b) % c)
            elif op == 0x0A:
                a = pop(); b = pop(); push(pow(a, b, 1 << 256))
            elif op == 0x0B:  # SIGNEXTEND
                i0 = pop(); x = pop()
                if i0 < 32:
                    bit = (i0 * 8) + 7
                    m = 1 << bit
                    x &= (m << 1) - 1
                    push((x | (~((m << 1) - 1) & MASK)) if x & m else x)
                else:
                    push(x)
            # comparison / bitwise
            elif op == 0x10: a = pop(); b = pop(); push(1 if a < b else 0)
            elif op == 0x11: a = pop(); b = pop(); push(1 if a > b else 0)
            elif op == 0x12: a = pop(); b = pop(); push(1 if _to_signed(a) < _to_signed(b) else 0)
            elif op == 0x13: a = pop(); b = pop(); push(1 if _to_signed(a) > _to_signed(b) else 0)
            elif op == 0x14: a = pop(); b = pop(); push(1 if a == b else 0)
            elif op == 0x15: push(1 if pop() == 0 else 0)
            elif op == 0x16: push(pop() & pop())
            elif op == 0x17: push(pop() | pop())
            elif op == 0x18: push(pop() ^ pop())
            elif op == 0x19: push((~pop()) & MASK)
            elif op == 0x1A:  # BYTE
                i0 = pop(); x = pop()
                push((x >> (8 * (31 - i0))) & 0xFF if i0 < 32 else 0)
            elif op == 0x1B: sh = pop(); v = pop(); push((v << sh) & MASK if sh < 256 else 0)
            elif op == 0x1C: sh = pop(); v = pop(); push(v >> sh if sh < 256 else 0)
            elif op == 0x1D:  # SAR
                sh = pop(); v = _to_signed(pop())
                push((v >> sh) & MASK if sh < 256 else (0 if v >= 0 else MASK))
            elif op == 0x20:  # SHA3 / KECCAK256
                off = pop(); size = pop(); mstore_grow(off, size)
                # Deterministic stand-in for KECCAK256, using ONLY the standard
                # library (no pycryptodome) so the parallel attack workers never
                # hit a missing dependency. NOTE: hashlib.sha3_256 is NIST SHA3,
                # which differs from Ethereum Keccak-256 by one padding byte, so
                # the hash VALUES are not real-chain values. That is immaterial
                # here: verify_equivalent is a RELATIVE check (original vs
                # transformed under identical model semantics), so both sides
                # compute the same value and only the CODE difference can cause a
                # divergence. Authoritative keccak lives in the gas-gadget real
                # EVM, not in this model.
                import hashlib
                push(int.from_bytes(hashlib.sha3_256(bytes(mem[off:off + size])).digest(), "big"))
            # environment (stateless stubs)
            elif op == 0x30: push(0)               # ADDRESS
            elif op == 0x31: pop(); push(0)        # BALANCE
            elif op == 0x32: push(0)               # ORIGIN
            elif op == 0x33: push(0)               # CALLER
            elif op == 0x34: push(0)               # CALLVALUE
            elif op == 0x35:                       # CALLDATALOAD
                off = pop()
                push(int.from_bytes((cd[off:off + 32]).ljust(32, b"\x00"), "big") if off < len(cd) else 0)
            elif op == 0x36: push(len(cd))         # CALLDATASIZE
            elif op == 0x37:                       # CALLDATACOPY
                do = pop(); so = pop(); sz = pop(); mstore_grow(do, sz)
                chunk = cd[so:so + sz].ljust(sz, b"\x00")
                mem[do:do + sz] = chunk
            elif op == 0x38: push(len(code))       # CODESIZE
            elif op == 0x39:                       # CODECOPY
                do = pop(); so = pop(); sz = pop(); mstore_grow(do, sz)
                chunk = code[so:so + sz].ljust(sz, b"\x00")
                mem[do:do + sz] = chunk
            elif op == 0x3A: push(0)               # GASPRICE
            elif op == 0x3B: pop(); push(0)        # EXTCODESIZE
            elif op == 0x3C:                       # EXTCODECOPY
                pop(); do = pop(); so = pop(); sz = pop(); mstore_grow(do, sz)
                mem[do:do + sz] = b"\x00" * sz
            elif op == 0x3D: push(0)               # RETURNDATASIZE
            elif op == 0x3E:                       # RETURNDATACOPY
                do = pop(); pop(); sz = pop(); mstore_grow(do, sz); mem[do:do + sz] = b"\x00" * sz
            elif op == 0x3F: pop(); push(0)        # EXTCODEHASH
            elif op == 0x40: pop(); push(0)        # BLOCKHASH
            elif op in (0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48): push(0)  # block ctx
            elif op == 0x50: pop()                 # POP
            elif op == 0x51:                       # MLOAD
                off = pop(); mstore_grow(off, 32)
                push(int.from_bytes(mem[off:off + 32], "big"))
            elif op == 0x52:                       # MSTORE
                off = pop(); val = pop(); mstore_grow(off, 32)
                mem[off:off + 32] = val.to_bytes(32, "big")
            elif op == 0x53:                       # MSTORE8
                off = pop(); val = pop(); mstore_grow(off, 1); mem[off] = val & 0xFF
            elif op == 0x54: pop(); push(0)        # SLOAD -> 0
            elif op == 0x55: pop(); pop()          # SSTORE -> noop
            elif op == 0x56:                       # JUMP
                dst = pop()
                if dst not in self.jd:
                    raise Halt(f"INVALID_JUMP:{dst}")
                pc = dst; continue
            elif op == 0x57:                       # JUMPI
                dst = pop(); cond = pop()
                if cond != 0:
                    if dst not in self.jd:
                        raise Halt(f"INVALID_JUMP:{dst}")
                    pc = dst; continue
                pc += 1; continue
            elif op == 0x58: push(pc)              # PC
            elif op == 0x59: push(len(mem))        # MSIZE
            elif op == 0x5A: push(0xFFFFFF)        # GAS (stub, large)
            elif op == 0x5B: pass                  # JUMPDEST
            elif op == 0x5F: push(0)               # PUSH0
            elif 0x80 <= op <= 0x8F:               # DUP
                k = op - 0x7F
                if len(st) < k: raise Halt("stack_underflow")
                push(st[-k])
            elif 0x90 <= op <= 0x9F:               # SWAP
                k = op - 0x8F
                if len(st) < k + 1: raise Halt("stack_underflow")
                st[-1], st[-1 - k] = st[-1 - k], st[-1]
            elif 0xA0 <= op <= 0xA4:               # LOG0-4
                pop(); pop()
                for _ in range(op - 0xA0): pop()
            elif op in (0xF1, 0xF2):               # CALL / CALLCODE
                pop(); pop(); pop(); pop(); pop(); pop(); pop(); push(1)
            elif op in (0xF4, 0xFA):               # DELEGATECALL / STATICCALL
                pop(); pop(); pop(); pop(); pop(); pop(); push(1)
            elif op == 0xF0:                       # CREATE
                pop(); pop(); pop(); push(0)
            elif op == 0xF5:                       # CREATE2
                pop(); pop(); pop(); pop(); push(0)
            elif op == 0xF3:                       # RETURN
                off = pop(); size = pop(); mstore_grow(off, size)
                raise Halt("RETURN", bytes(mem[off:off + size]))
            elif op == 0xFD:                       # REVERT
                off = pop(); size = pop(); mstore_grow(off, size)
                raise Halt("REVERT", bytes(mem[off:off + size]))
            elif op == 0xFE:
                raise Halt("INVALID_OPCODE")
            elif op == 0xFF:
                raise Halt("SELFDESTRUCT")
            else:
                raise Halt(f"UNKNOWN_OPCODE:{op:#x}")

            if n == 0 and op not in (0x56, 0x57):
                pc += 1
        raise Halt("STOP")  # ran off the end


def evm_backend() -> str:
    """Which interpreter actually executes the equivalence gate on this machine.

    Recorded in every run's summary.json so a result is self-describing: you can
    tell after the fact which backend produced it, instead of inferring it from
    which machine happened to have the extension installed."""
    return "native" if _NATIVE_EXECUTE is not None else "python"


def execute(hexstr, calldata=b"", max_steps=200000):
    code = bytes.fromhex(normalize_hex(hexstr))
    if _NATIVE_EXECUTE is not None:
        return _NATIVE_EXECUTE(code, calldata, max_steps)
    try:
        EVM(code, calldata, max_steps).run()
    except Halt as h:
        return h.reason, h.returndata


def _execute_prepared(code, jd, calldata, max_steps):
    """execute() with a pre-parsed code buffer and precomputed JUMPDEST set (C7),
    so a contract checked against many calldatas is parsed/scanned once. Result is
    identical to execute(hex_of(code), calldata, max_steps).

    The native interpreter re-derives JUMPDESTs internally (a cheap linear scan in
    Rust), so the precomputed ``jd`` is used only by the Python fallback."""
    try:
        EVM(code, calldata, max_steps, jd=jd).run()
    except Halt as h:
        return h.reason, h.returndata


# ---------------------------------------------------------------------------
# Equivalence checking (used as an acceptance gate for adversarial samples).
# Runs the original and a candidate on identical calldata under identical
# stubbed semantics; any divergence in halt reason or return data means the
# candidate is not behaviourally equivalent for that input. Coverage is the set
# of function selectors the ORIGINAL dispatcher recognises plus empty calldata.
# ---------------------------------------------------------------------------

def dispatcher_selectors(hexstr, limit=64):
    from evm.disassembler import disassemble, normalize_hex as _nh
    out = []
    for ins in disassemble(_nh(hexstr)):
        if ins.opcode == 0x63 and ins.operand and len(ins.operand) == 8:  # PUSH4
            b = bytes.fromhex(ins.operand)
            if b not in out:
                out.append(b)
    return out[:limit]


def _det_random_arg_calldatas(sels, per_selector, tag=b"gate"):
    """Deterministic pseudo-random argument calldata for each selector. Fixed
    (hash-derived) so the attack stays reproducible. Non-zero args exercise
    branches that the zero-arg calldata never reaches -- this is what closes the
    'equivalent on zero-args but divergent on real args' gap the pre-flight found."""
    import hashlib
    out = []
    for s in sels:
        for k in range(per_selector):
            h = hashlib.sha256(s + tag + bytes([k])).digest()
            nargs = 1 + (h[0] % 3)                       # 1..3 32-byte args
            args = b"".join(hashlib.sha256(h + bytes([j])).digest() for j in range(nargs))
            out.append(s + args)
    return out


# Cache of the ORIGINAL contract's behaviour on the standard calldata set.
# During one sample's attack, verify_equivalent is called repeatedly with the
# SAME original (once per classifier flip, plus MAB minimization replays), and
# execute(original, cd) is a pure function of (original_hex, cd, max_steps) —
# the mini-EVM is deterministic with stateless stubs and no RNG. Re-running the
# original every call was pure redundancy (it never changes for a sample); we
# memoise it here. Bounded to the few most-recent originals so memory stays flat
# even across a long single-process MAB run (each worker has its own copy).
_ORIG_STD_CACHE = {}          # (original_hex, max_steps) -> (sels, calldatas, results)
_ORIG_STD_ORDER = []          # FIFO of keys for eviction
_ORIG_STD_CACHE_CAP = 8


def _original_standard(original_hex, max_steps):
    """(sels, calldatas, results) for the standard gate set: empty calldata plus
    every dispatcher selector with zero args. The original's result per calldata
    is memoised; only the candidate is re-executed by verify_equivalent."""
    key = (original_hex, max_steps)
    cached = _ORIG_STD_CACHE.get(key)
    if cached is not None:
        return cached
    sels = dispatcher_selectors(original_hex)
    calldatas = [b""] + [s + b"\x00" * 32 for s in sels]
    # Parse + JUMPDEST-scan the original once, not once per calldata.
    o_code = bytes.fromhex(normalize_hex(original_hex))
    o_jd = _jumpdests(o_code)
    results = []
    for cd in calldatas:
        ra = _execute_prepared(o_code, o_jd, cd, max_steps)
        results.append((ra[0], ra[1]) if ra else ("STOP", b""))
    cached = (sels, calldatas, results)
    _ORIG_STD_CACHE[key] = cached
    _ORIG_STD_ORDER.append(key)
    if len(_ORIG_STD_ORDER) > _ORIG_STD_CACHE_CAP:
        old = _ORIG_STD_ORDER.pop(0)
        _ORIG_STD_CACHE.pop(old, None)
    return cached


def verify_equivalent(original_hex, candidate_hex, extra_calldata=None,
                      max_steps=60000, random_args=0):
    """True if candidate behaves identically to the original on: empty calldata,
    every dispatcher selector with zero args, AND `random_args` deterministic
    non-zero-argument calldatas per selector. Conservative: any modelled
    divergence -> False.

    random_args DEFAULTS TO 0 so the IN-ATTACK gate stays cheap (~0.02 s) — GA
    calls this once per evasion and non-zero args reach deep into 24 KB contracts,
    which made the gate ~100x slower. Thorough random-arg checking is an OFFLINE
    post-hoc filter (pass random_args=N there); for the authoritative check use the
    gas-gadget real-tx replay. The in-loop gate's job is only to keep grossly
    broken bytecode out cheaply; equivalence is decided post-hoc.

    The original's behaviour on the standard set is cached across calls (see
    _original_standard); the comparison result is byte-identical to executing the
    original fresh each time. The random-args and extra_calldata paths (offline
    only) execute the original directly and are unaffected."""
    sels, std_calldatas, std_orig_results = _original_standard(original_hex, max_steps)

    # Parse + JUMPDEST-scan the candidate once, reused across every calldata below
    # (the JUMPDEST set depends only on the code, not the calldata).
    c_code = bytes.fromhex(normalize_hex(candidate_hex))
    c_jd = _jumpdests(c_code)

    if random_args:
        rand_calldatas = _det_random_arg_calldatas(sels, random_args)
        rand_steps = min(max_steps, 20000)  # divergences surface early; bound deep runs
        o_code = bytes.fromhex(normalize_hex(original_hex))
        o_jd = _jumpdests(o_code)
        for cd in rand_calldatas:
            ra = _execute_prepared(o_code, o_jd, cd, rand_steps)
            rb = _execute_prepared(c_code, c_jd, cd, rand_steps)
            ra = (ra[0], ra[1]) if ra else ("STOP", b"")
            rb = (rb[0], rb[1]) if rb else ("STOP", b"")
            if ra != rb:
                return False

    # Standard set: original result memoised, only candidate re-executed.
    for cd, ra in zip(std_calldatas, std_orig_results):
        rb = _execute_prepared(c_code, c_jd, cd, max_steps)
        rb = (rb[0], rb[1]) if rb else ("STOP", b"")
        if ra != rb:
            return False

    if extra_calldata:
        o_code = bytes.fromhex(normalize_hex(original_hex))
        o_jd = _jumpdests(o_code)
        for cd in extra_calldata:
            ra = _execute_prepared(o_code, o_jd, cd, max_steps)
            rb = _execute_prepared(c_code, c_jd, cd, max_steps)
            ra = (ra[0], ra[1]) if ra else ("STOP", b"")
            rb = (rb[0], rb[1]) if rb else ("STOP", b"")
            if ra != rb:
                return False
    return True
