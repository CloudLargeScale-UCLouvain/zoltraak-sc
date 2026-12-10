//! Native port of evm/mini_evm.py's stateless mini-EVM interpreter.
//!
//! CORRECTNESS BAR: `evm_execute(code, calldata, max_steps)` must return a
//! (reason, returndata) pair byte-for-byte identical to the Python
//! `mini_evm.execute` for every input. The Python code is the spec; this is a
//! literal translation. Differential-tested against Python before it is wired in.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use primitive_types::{U256, U512};
use sha3::{Digest, Sha3_256};

const MEM_CAP: usize = 1 << 24; // 16 MB, matches Python

#[inline]
fn push_size(op: u8) -> usize {
    if (0x60..=0x7f).contains(&op) { (op - 0x5f) as usize } else { 0 }
}

fn jumpdests(code: &[u8]) -> std::collections::HashSet<usize> {
    let mut jd = std::collections::HashSet::new();
    let mut i = 0usize;
    let n = code.len();
    while i < n {
        let op = code[i];
        if op == 0x5b {
            jd.insert(i);
        }
        i += 1 + push_size(op);
    }
    jd
}

#[inline]
fn is_neg(x: &U256) -> bool { x.bit(255) }
#[inline]
fn neg(x: U256) -> U256 { (!x).overflowing_add(U256::one()).0 }
#[inline]
fn absv(x: U256) -> U256 { if is_neg(&x) { neg(x) } else { x } }

fn to512(x: &U256) -> U512 {
    let mut b = [0u8; 32];
    x.to_big_endian(&mut b);
    let mut w = [0u8; 64];
    w[32..].copy_from_slice(&b);
    U512::from_big_endian(&w)
}
fn low256(x: U512) -> U256 {
    let mut b = [0u8; 64];
    x.to_big_endian(&mut b);
    U256::from_big_endian(&b[32..])
}

struct Halt {
    reason: String,
    ret: Vec<u8>,
}

/// Faithful translation of EVM.run(). Returns (reason, returndata).
fn run(code: &[u8], cd: &[u8], max_steps: u64) -> (String, Vec<u8>) {
    let jd = jumpdests(code);
    match run_inner(code, cd, max_steps, &jd) {
        Ok(()) => ("STOP".to_string(), Vec::new()), // ran off the end
        Err(h) => (h.reason, h.ret),
    }
}

fn run_inner(
    code: &[u8],
    cd: &[u8],
    max_steps: u64,
    jd: &std::collections::HashSet<usize>,
) -> Result<(), Halt> {
    let mask_max = U256::MAX;
    let mut st: Vec<U256> = Vec::with_capacity(64);
    let mut mem: Vec<u8> = Vec::new();
    let mut pc: usize = 0;
    let mut steps: u64 = 0;
    let n = code.len();

    // helpers as closures would borrow mem/st; use macros/inline instead.
    macro_rules! pop {
        () => {{
            match st.pop() {
                Some(v) => v,
                None => return Err(Halt { reason: "stack_underflow".into(), ret: vec![] }),
            }
        }};
    }
    // mem grow; returns Err on OOG
    macro_rules! grow {
        ($off:expr, $size:expr) => {{
            let off: U256 = $off;
            let size: U256 = $size;
            if !size.is_zero() {
                let cap = U256::from(MEM_CAP);
                // end = off + size (full precision). If either exceeds MEM_CAP -> oog.
                if off > cap || size > cap {
                    return Err(Halt { reason: "memory_oog".into(), ret: vec![] });
                }
                let o = off.as_usize();
                let s = size.as_usize();
                let end = o + s;
                if end > MEM_CAP {
                    return Err(Halt { reason: "memory_oog".into(), ret: vec![] });
                }
                if end > mem.len() {
                    mem.resize(end, 0);
                }
            }
        }};
    }

    while pc < n {
        steps += 1;
        if steps > max_steps {
            return Err(Halt { reason: "step_limit".into(), ret: vec![] });
        }
        let op = code[pc];

        // PUSH
        let psz = push_size(op);
        if psz > 0 {
            let mut buf = [0u8; 32];
            let avail_end = std::cmp::min(pc + 1 + psz, n);
            let src = &code[pc + 1..avail_end];
            // big-endian into the low bytes (right-aligned)
            buf[32 - psz..32 - psz + src.len()].copy_from_slice(src);
            st.push(U256::from_big_endian(&buf));
            pc += 1 + psz;
            continue;
        }

        match op {
            0x00 => return Err(Halt { reason: "STOP".into(), ret: vec![] }),
            0x01 => { let a = pop!(); let b = pop!(); st.push(a.overflowing_add(b).0); }
            0x02 => { let a = pop!(); let b = pop!(); st.push(a.overflowing_mul(b).0); }
            0x03 => { let a = pop!(); let b = pop!(); st.push(a.overflowing_sub(b).0); }
            0x04 => { let a = pop!(); let b = pop!(); st.push(if b.is_zero() { U256::zero() } else { a / b }); }
            0x05 => { // SDIV
                let a = pop!(); let b = pop!();
                if b.is_zero() { st.push(U256::zero()); }
                else {
                    let q = absv(a) / absv(b);
                    st.push(if is_neg(&a) ^ is_neg(&b) { neg(q) } else { q });
                }
            }
            0x06 => { let a = pop!(); let b = pop!(); st.push(if b.is_zero() { U256::zero() } else { a % b }); }
            0x07 => { // SMOD
                let a = pop!(); let b = pop!();
                if b.is_zero() { st.push(U256::zero()); }
                else {
                    let r = absv(a) % absv(b);
                    st.push(if is_neg(&a) { neg(r) } else { r });
                }
            }
            0x08 => { // ADDMOD
                let a = pop!(); let b = pop!(); let c = pop!();
                if c.is_zero() { st.push(U256::zero()); }
                else { st.push(low256((to512(&a) + to512(&b)) % to512(&c))); }
            }
            0x09 => { // MULMOD
                let a = pop!(); let b = pop!(); let c = pop!();
                if c.is_zero() { st.push(U256::zero()); }
                else { st.push(low256((to512(&a) * to512(&b)) % to512(&c))); }
            }
            0x0a => { // EXP: pow(a,b,2^256) via square-and-multiply (wrapping = mod 2^256)
                let a = pop!(); let mut b = pop!();
                let mut base = a;
                let mut result = U256::one();
                while !b.is_zero() {
                    if b.bit(0) { result = result.overflowing_mul(base).0; }
                    base = base.overflowing_mul(base).0;
                    b = b >> 1;
                }
                st.push(result);
            }
            0x0b => { // SIGNEXTEND
                let i0 = pop!(); let x = pop!();
                if i0 < U256::from(32) {
                    let bit = i0.as_usize() * 8 + 7;
                    let m = U256::one() << bit;
                    let low_mask = (m << 1).overflowing_sub(U256::one()).0;
                    let xx = x & low_mask;
                    if !(xx & m).is_zero() { st.push(xx | !low_mask); } else { st.push(xx); }
                } else { st.push(x); }
            }
            0x10 => { let a = pop!(); let b = pop!(); st.push(bool_u(a < b)); }
            0x11 => { let a = pop!(); let b = pop!(); st.push(bool_u(a > b)); }
            0x12 => { let a = pop!(); let b = pop!(); st.push(bool_u(slt(&a, &b))); }
            0x13 => { let a = pop!(); let b = pop!(); st.push(bool_u(slt(&b, &a))); }
            0x14 => { let a = pop!(); let b = pop!(); st.push(bool_u(a == b)); }
            0x15 => { let a = pop!(); st.push(bool_u(a.is_zero())); }
            0x16 => { let a = pop!(); let b = pop!(); st.push(a & b); }
            0x17 => { let a = pop!(); let b = pop!(); st.push(a | b); }
            0x18 => { let a = pop!(); let b = pop!(); st.push(a ^ b); }
            0x19 => { let a = pop!(); st.push(!a); }
            0x1a => { // BYTE
                let i0 = pop!(); let x = pop!();
                if i0 < U256::from(32) {
                    let sh = 8 * (31 - i0.as_usize());
                    st.push((x >> sh) & U256::from(0xffu64));
                } else { st.push(U256::zero()); }
            }
            0x1b => { let sh = pop!(); let v = pop!(); st.push(if sh < U256::from(256) { v << sh.as_usize() } else { U256::zero() }); }
            0x1c => { let sh = pop!(); let v = pop!(); st.push(if sh < U256::from(256) { v >> sh.as_usize() } else { U256::zero() }); }
            0x1d => { // SAR
                let sh = pop!(); let v = pop!();
                if sh < U256::from(256) {
                    let s = sh.as_usize();
                    let shifted = v >> s;
                    if is_neg(&v) {
                        let top = if s == 0 { U256::zero() } else { !(mask_max >> s) };
                        st.push(shifted | top);
                    } else { st.push(shifted); }
                } else {
                    st.push(if is_neg(&v) { mask_max } else { U256::zero() });
                }
            }
            0x20 => { // KECCAK256 (NIST SHA3-256 stand-in, matches hashlib.sha3_256)
                let off = pop!(); let size = pop!();
                grow!(off, size);
                let mut hasher = Sha3_256::new();
                if !size.is_zero() {
                    // size>0 -> grow validated off<=cap and grew mem to off+size
                    let o = off.as_usize(); let s = size.as_usize();
                    hasher.update(&mem[o..o + s]);
                }
                let digest = hasher.finalize();
                st.push(U256::from_big_endian(&digest));
            }
            0x30 => st.push(U256::zero()),
            0x31 => { let _ = pop!(); st.push(U256::zero()); }
            0x32 => st.push(U256::zero()),
            0x33 => st.push(U256::zero()),
            0x34 => st.push(U256::zero()),
            0x35 => { // CALLDATALOAD
                let off = pop!();
                if off < U256::from(cd.len()) {
                    let o = off.as_usize();
                    let mut buf = [0u8; 32];
                    let end = std::cmp::min(o + 32, cd.len());
                    buf[..end - o].copy_from_slice(&cd[o..end]);
                    st.push(U256::from_big_endian(&buf));
                } else { st.push(U256::zero()); }
            }
            0x36 => st.push(U256::from(cd.len())),
            0x37 => { let (d, s, z) = (pop!(), pop!(), pop!()); grow!(d, z); copy_into(&mut mem, d, cd, s, z); }
            0x38 => st.push(U256::from(code.len())),
            0x39 => { let (d, s, z) = (pop!(), pop!(), pop!()); grow!(d, z); copy_into(&mut mem, d, code, s, z); }
            0x3a => st.push(U256::zero()),
            0x3b => { let _ = pop!(); st.push(U256::zero()); }
            0x3c => { let _ = pop!(); let d = pop!(); let _s = pop!(); let z = pop!(); grow!(d, z); zero_into(&mut mem, d, z); }
            0x3d => st.push(U256::zero()),
            0x3e => { let d = pop!(); let _ = pop!(); let z = pop!(); grow!(d, z); zero_into(&mut mem, d, z); }
            0x3f => { let _ = pop!(); st.push(U256::zero()); }
            0x40 => { let _ = pop!(); st.push(U256::zero()); }
            0x41 | 0x42 | 0x43 | 0x44 | 0x45 | 0x46 | 0x47 | 0x48 => st.push(U256::zero()),
            0x50 => { let _ = pop!(); }
            0x51 => { // MLOAD
                let off = pop!(); grow!(off, U256::from(32));
                let o = off.as_usize();
                st.push(U256::from_big_endian(&mem[o..o + 32]));
            }
            0x52 => { // MSTORE
                let off = pop!(); let val = pop!(); grow!(off, U256::from(32));
                let o = off.as_usize();
                val.to_big_endian(&mut mem[o..o + 32]);
            }
            0x53 => { // MSTORE8
                let off = pop!(); let val = pop!(); grow!(off, U256::from(1));
                let o = off.as_usize();
                mem[o] = val.byte(0);
            }
            0x54 => { let _ = pop!(); st.push(U256::zero()); }
            0x55 => { let _ = pop!(); let _ = pop!(); }
            0x56 => { // JUMP
                let dst = pop!();
                match jump_target(&dst, code.len(), jd) {
                    Some(t) => { pc = t; continue; }
                    None => return Err(Halt { reason: format!("INVALID_JUMP:{}", dst), ret: vec![] }),
                }
            }
            0x57 => { // JUMPI
                let dst = pop!(); let cond = pop!();
                if !cond.is_zero() {
                    match jump_target(&dst, code.len(), jd) {
                        Some(t) => { pc = t; continue; }
                        None => return Err(Halt { reason: format!("INVALID_JUMP:{}", dst), ret: vec![] }),
                    }
                } else { pc += 1; continue; }
            }
            0x58 => st.push(U256::from(pc)),
            0x59 => st.push(U256::from(mem.len())),
            0x5a => st.push(U256::from(0xffffffu64)),
            0x5b => { /* JUMPDEST */ }
            0x5f => st.push(U256::zero()),
            0x80..=0x8f => { // DUP
                let k = (op - 0x7f) as usize;
                if st.len() < k { return Err(Halt { reason: "stack_underflow".into(), ret: vec![] }); }
                let v = st[st.len() - k];
                st.push(v);
            }
            0x90..=0x9f => { // SWAP
                let k = (op - 0x8f) as usize;
                if st.len() < k + 1 { return Err(Halt { reason: "stack_underflow".into(), ret: vec![] }); }
                let l = st.len();
                st.swap(l - 1, l - 1 - k);
            }
            0xa0..=0xa4 => { // LOG0-4
                let _ = pop!(); let _ = pop!();
                for _ in 0..(op - 0xa0) { let _ = pop!(); }
            }
            0xf1 | 0xf2 => { for _ in 0..7 { let _ = pop!(); } st.push(U256::one()); }
            0xf4 | 0xfa => { for _ in 0..6 { let _ = pop!(); } st.push(U256::one()); }
            0xf0 => { for _ in 0..3 { let _ = pop!(); } st.push(U256::zero()); }
            0xf5 => { for _ in 0..4 { let _ = pop!(); } st.push(U256::zero()); }
            0xf3 => { // RETURN
                let off = pop!(); let size = pop!(); grow!(off, size);
                let ret = if size.is_zero() { Vec::new() }
                          else { let o = off.as_usize(); mem[o..o + size.as_usize()].to_vec() };
                return Err(Halt { reason: "RETURN".into(), ret });
            }
            0xfd => { // REVERT
                let off = pop!(); let size = pop!(); grow!(off, size);
                let ret = if size.is_zero() { Vec::new() }
                          else { let o = off.as_usize(); mem[o..o + size.as_usize()].to_vec() };
                return Err(Halt { reason: "REVERT".into(), ret });
            }
            0xfe => return Err(Halt { reason: "INVALID_OPCODE".into(), ret: vec![] }),
            0xff => return Err(Halt { reason: "SELFDESTRUCT".into(), ret: vec![] }),
            _ => return Err(Halt { reason: format!("UNKNOWN_OPCODE:{:#x}", op), ret: vec![] }),
        }

        // non-PUSH, non-JUMP/JUMPI fall through to here
        pc += 1;
    }
    Ok(())
}

#[inline]
fn bool_u(b: bool) -> U256 { if b { U256::one() } else { U256::zero() } }

#[inline]
fn slt(a: &U256, b: &U256) -> bool {
    let na = is_neg(a); let nb = is_neg(b);
    if na != nb { na } else { a < b }
}

/// dst is a valid jump target iff it fits in code range and is a JUMPDEST.
#[inline]
fn jump_target(dst: &U256, codelen: usize, jd: &std::collections::HashSet<usize>) -> Option<usize> {
    if *dst < U256::from(codelen) {
        let d = dst.as_usize();
        if jd.contains(&d) { return Some(d); }
    }
    None
}

/// mem[d..d+z] = src[s..s+z] with right zero-padding; s may exceed src.len().
fn copy_into(mem: &mut [u8], d: U256, src: &[u8], s: U256, z: U256) {
    // z==0 -> Python does mem[do:do]=b"" (no-op even for a huge do); the grow!
    // for z==0 also skipped the offset check, so d may be unbounded here.
    if z.is_zero() { return; }
    let d = d.as_usize();
    let z = z.as_usize();
    let s_start = if s >= U256::from(src.len()) { src.len() } else { s.as_usize() };
    for i in 0..z {
        let si = s_start + i;
        mem[d + i] = if si < src.len() { src[si] } else { 0 };
    }
}

fn zero_into(mem: &mut [u8], d: U256, z: U256) {
    if z.is_zero() { return; }
    let d = d.as_usize();
    let z = z.as_usize();
    for i in 0..z { mem[d + i] = 0; }
}

/// evm_execute(code_bytes, calldata_bytes, max_steps) -> (reason:str, returndata:bytes)
#[pyfunction]
fn evm_execute(py: Python, code: &[u8], calldata: &[u8], max_steps: u64) -> PyResult<(String, PyObject)> {
    let (reason, ret) = run(code, calldata, max_steps);
    Ok((reason, PyBytes::new_bound(py, &ret).into()))
}

#[pyfunction]
fn ping() -> &'static str { "zoltraak_native ok" }

#[pymodule]
fn zoltraak_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_function(wrap_pyfunction!(evm_execute, m)?)?;
    Ok(())
}
