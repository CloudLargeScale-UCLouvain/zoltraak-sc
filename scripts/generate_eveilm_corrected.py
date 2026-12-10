#!/usr/bin/env python3
"""
Generate EVeilM-obfuscated contracts, with the address-fixup step repaired.

Background: the bytecode released with De Rosa et al.'s "Seeing Through EVM
Bytecode Obfuscation" was produced by a batch script that never calls
`Contract.link_jumpdest_push()`. That call is what makes a jump operand track
its target as insertions shift the code, so without it every pre-existing jump
keeps a pre-shift address. See Docs/eveilm_baseline.md.

This script runs the same obfuscator with that call restored, so we can compare
against prior work at its best rather than against bytecode that fails to deploy.

Two things it has to reconstruct, because they are not in the released artifact:

1. **Technique selection.** `Obfuscator` takes a single `obf_type` string and
   hard-codes tests like `if self.obf_type in ("full", "spamjumpdest",
   "jumptransfo")`. There is no way to request an arbitrary combination such as
   "AddManip + JumpTransform", which the released corpora contain. We supply `_TechniqueSet`, a str subclass whose equality matches
   every enabled technique name, which drives the existing dispatch untouched.

2. **What JumpTransform implies.** In the shipped code `jumptransfo` also
   triggers `spam_jumpdest` and `cfg_spammer`. Their released data says
   otherwise: combo12 (S+J, +311 B) = combo08 (J, +294 B) + 18 B, so J does
   *not* include spam_jumpdest; and J alone at +294 B far exceeds pure jump
   splitting (~129 B), which `cfg_spammer(10)` accounts for. Hence the defaults
   below. Both are switchable so the choice can be validated rather than assumed
   (see --no-fix).

**Validate before trusting.** Run with `--no-fix` first and check that the
per-configuration byte deltas reproduce the released corpora. Only once the
fingerprint matches does a repaired run mean anything.

Usage:
    # Phase 1b — reproduce the released artifact (repair OFF)
    python scripts/generate_eveilm_corrected.py \\
        --contracts models/phishing1_PhishingHook/test_common_correct_malicious.txt \\
        --out-dir /tmp/eveilm_asshipped --combos all --limit 20 --no-fix

    # Real run — repair ON
    python scripts/generate_eveilm_corrected.py \\
        --contracts models/phishing1_PhishingHook/test_common_correct_malicious.txt \\
        --out-dir data/baselines/eveilm_fixed/phishing1_PhishingHook \\
        --combos all --workers 12
"""

import argparse
import contextlib
import io
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# Written when the obfuscator raises. Distinct from De Rosa's <<PLACEHOLDER>>
# so our failures never get mistaken for theirs.
FAILED = "<<FAILED>>"

TECHNIQUE_BY_BIT = {
    1: "addmanip",
    2: "funcsigtransfo",
    4: "spamjumpdest",
    8: "jumptransfo",
}

_EVEILM = None      # set per worker
_OPTS = None


class _TechniqueSet(str):
    """Matches several technique names at once.

    EVeilM dispatches on `self.obf_type in ("full", "addmanip", ...)`, which
    compares element-by-element with `==`. Subclassing str and overriding
    equality lets one object stand for a set of techniques without touching
    their code. Never contains "full" or "deadcode", so those branches stay off.
    """

    def __new__(cls, names):
        obj = super().__new__(cls, "+".join(sorted(names)) or "none")
        obj.names = frozenset(names)
        return obj

    def __eq__(self, other):
        return other in self.names

    def __ne__(self, other):
        return other not in self.names

    def __hash__(self):
        return hash(str(self))


def techniques_for(combo: int):
    return {TECHNIQUE_BY_BIT[b] for b in (1, 2, 4, 8) if combo & b}


def _init_worker(eveilm_path, opts):
    """Import EVeilM once per worker and gate the two implied side effects."""
    global _EVEILM, _OPTS
    sys.path.insert(0, eveilm_path)
    from obfuscator.obfuscator import Obfuscator
    from disassembler.disassembler import evmcode_string_to_list
    from contract.contract import Contract

    # `jumptransfo` implies spam_jumpdest and cfg_spammer in the shipped code,
    # and spam_jumpdest can only be invoked once per run. The released data says
    # it happens once per *requesting technique*: their J alone (+321.8 B)
    # equals a run with spam enabled, and their S+J (+338.3 B) is a further +18.
    # So gate spam by a call count rather than a boolean.
    _spam = Obfuscator.spam_jumpdest

    def spam_n(self, *a, _orig=_spam, **kw):
        out = None
        for _ in range(getattr(self, "_spam_calls", 1)):
            out = _orig(self, *a, **kw)
        return out

    Obfuscator.spam_jumpdest = spam_n

    _cfg = Obfuscator.cfg_spammer

    def cfg_gated(self, *a, _orig=_cfg, **kw):
        if getattr(self, "_allow_cfgspam", True):
            return _orig(self, *a, **kw)
        return None

    Obfuscator.cfg_spammer = cfg_gated

    if opts["fix_funcsig"]:
        _patch_func_sig_transformer(Obfuscator)

    _EVEILM = (Obfuscator, evmcode_string_to_list, Contract)
    _OPTS = opts


def _patch_func_sig_transformer(Obfuscator):
    """Repair the off-by-two that makes FuncSigTransform delete code.

    The original grows the matched window from L to L+2 items and then writes it
    back over `opcode[start : start + len(contract_func)]` — which is now L+2.
    That destroys the two instructions *after* the pattern. Their Figure 2, the
    docstring, and the `added_bytes` return value all describe pure insertion,
    so the window should not grow.

    Body below is their code verbatim, with one line changed (marked). Names are
    taken from their module namespace so the bindings are identical.
    """
    import obfuscator.obfuscator as OB

    def func_sig_transformer(self, start_index, contract_func):
        original_bytes = OB.get_opcode_list_byte_length(contract_func)
        window_len = len(contract_func)          # <-- CAPTURED BEFORE THE INSERTS
        added_bytes = 0

        for i in range(len(contract_func)):
            if isinstance(contract_func[i], OB.PUSH) and contract_func[i].byte_amount == 4:
                func_sig = contract_func[i].value
                self.contract.func_sig[func_sig] = OB.get_function_name(func_sig)
                rd_func_sig = OB.gen_random_func_sig_lower_than(func_sig)
                transformed = OB.compute_adjusted_push(contract_func[i], -int(rd_func_sig, 16))
                contract_func[i].value = transformed

                contract_func.insert(i + 1, OB.PUSH(4, rd_func_sig, random=True))
                contract_func.insert(i + 2, OB.ADD())
                OB.set_obf_attr_to_true(contract_func)

                # CHANGED: was start_index + len(contract_func), i.e. L+2, which
                # overwrote the two instructions following the pattern.
                self.contract.opcode[start_index:start_index + window_len] = contract_func
                self.contract.opcode = self.contract.opcode  # trigger re-calculation

                added_bytes = OB.get_opcode_list_byte_length(contract_func) - original_bytes
                return added_bytes
        return added_bytes

    Obfuscator.func_sig_transformer = func_sig_transformer


def _obfuscate(job):
    """Obfuscate one contract under one configuration. Returns (idx, hex|FAILED, err)."""
    idx, bytecode, combo = job
    Obfuscator, to_list, Contract = _EVEILM
    names = techniques_for(combo)

    # Placement randomness is seedable; the injected constants use `secrets`
    # and are not. Seeding per (contract, combo) makes placement reproducible.
    random.seed(f"{_OPTS['seed']}:{idx}:{combo}")

    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):          # EVeilM is very chatty
            contract = Contract(f"c{idx}", to_list(bytecode))
            contract.update_pc()
            if not _OPTS["no_fix"]:
                contract.link_jumpdest_push()          # <-- the repair
            obf = Obfuscator(contract, _TechniqueSet(names))
            obf._spam_calls = (bool(combo & 4)
                               + bool("jumptransfo" in names and _OPTS["j_implies_spam"]))
            obf._allow_cfgspam = "jumptransfo" in names and _OPTS["j_implies_cfgspam"]
            obf.obfuscate_contract()
            contract.update_pc()
            out = contract.get_full_bytecode()
        if not out or not isinstance(out, str):
            return idx, FAILED, "empty output"
        return idx, out.strip(), None
    except Exception as exc:
        return idx, FAILED, f"{type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contracts", required=True,
                    help="One hex bytecode per line; output stays line-aligned with it")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eveilm", default=str(Path.home() / "EVeilM"),
                    help="Path to the EVeilM checkout")
    ap.add_argument("--combos", default="all",
                    help="'all' (1..15) or a comma-separated list, e.g. 1,2,4,8,15")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None, help="First N contracts only")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-fix", action="store_true",
                    help="Skip link_jumpdest_push() — reproduces the released artifact")
    ap.add_argument("--fix-funcsig", action="store_true",
                    help="Also repair the off-by-two in func_sig_transformer that "
                         "deletes two instructions per function selector")
    ap.add_argument("--j-no-spam", action="store_true",
                    help="Stop JumpTransform running spam_jumpdest (default: it does, "
                         "matching the released per-combo byte deltas)")
    ap.add_argument("--j-no-cfgspam", action="store_true",
                    help="Stop JumpTransform running cfg_spammer (default: it does)")
    args = ap.parse_args()

    eveilm = Path(args.eveilm).expanduser().resolve()
    if not (eveilm / "obfuscator" / "obfuscator.py").exists():
        raise SystemExit(f"No EVeilM checkout at {eveilm}")

    combos = (list(range(1, 16)) if args.combos.strip().lower() == "all"
              else [int(c) for c in args.combos.split(",") if c.strip()])
    for c in combos:
        if not 1 <= c <= 15:
            raise SystemExit(f"combo must be 1..15, got {c}")

    contracts = [l.strip() for l in Path(args.contracts).read_text().splitlines() if l.strip()]
    if args.limit:
        contracts = contracts[:args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    opts = {"seed": args.seed, "no_fix": args.no_fix,
            "fix_funcsig": args.fix_funcsig,
            "j_implies_spam": not args.j_no_spam,
            "j_implies_cfgspam": not args.j_no_cfgspam}

    print(f"EVeilM     : {eveilm}")
    print(f"contracts  : {len(contracts)} from {args.contracts}")
    print(f"combos     : {combos}")
    print(f"repair     : {'OFF (reproducing released artifact)' if args.no_fix else 'ON'}"
          f"{'  + func_sig off-by-two' if args.fix_funcsig else ''}")
    print(f"J implies  : spam_jumpdest={opts['j_implies_spam']} "
          f"cfg_spammer={opts['j_implies_cfgspam']}")
    print(f"workers    : {args.workers}\n")

    summary = {}
    t_all = time.time()
    with Pool(args.workers, initializer=_init_worker,
              initargs=(str(eveilm), opts), maxtasksperchild=50) as pool:
        for combo in combos:
            t0 = time.time()
            jobs = [(i, bc, combo) for i, bc in enumerate(contracts)]
            rows = [None] * len(contracts)
            errors = {}
            for idx, out, err in pool.imap_unordered(_obfuscate, jobs, chunksize=4):
                rows[idx] = out
                if err:
                    errors[idx] = err

            path = out_dir / f"combo{combo:02d}.txt"
            path.write_text("\n".join(rows) + "\n")

            # PAIRED: average over the contracts this configuration actually
            # emitted, against those same contracts' originals. Comparing a
            # mean-over-produced against a mean-over-all originals is what makes
            # FuncSigTransform look like it shrinks bytecode by 25% when it adds
            # ~3 B — the failures are not a random subset, they are the large
            # contracts.
            kept = [i for i, r in enumerate(rows) if r != FAILED]
            ok = [rows[i] for i in kept]
            orig_mean = (sum(len(contracts[i]) for i in kept) / len(kept) / 2) if kept else 0.0
            new_mean = (sum(map(len, ok)) / len(ok) / 2) if ok else 0.0
            elapsed = time.time() - t0
            summary[combo] = {
                "techniques": sorted(techniques_for(combo)),
                "n": len(rows), "n_failed": len(rows) - len(ok),
                "mean_bytes": round(new_mean, 1),
                "delta_bytes": round(new_mean - orig_mean, 1),
                "seconds": round(elapsed, 1),
            }
            print(f"  combo{combo:02d} {'+'.join(sorted(techniques_for(combo))):<45} "
                  f"Δ={new_mean - orig_mean:+8.1f} B  failed={len(rows)-len(ok):<4} "
                  f"{elapsed:6.1f}s")
            if errors:
                (out_dir / f"combo{combo:02d}.errors.json").write_text(
                    json.dumps(errors, indent=2))

    (out_dir / "manifest.json").write_text(json.dumps({
        "source_contracts": str(Path(args.contracts).resolve()),
        "n_contracts": len(contracts),
        "eveilm_path": str(eveilm),
        "repair_applied": not args.no_fix,
        "funcsig_offbytwo_fixed": args.fix_funcsig,
        "seed": args.seed,
        "j_implies_spam": opts["j_implies_spam"],
        "j_implies_cfgspam": opts["j_implies_cfgspam"],
        "note": "Placement randomness is seeded; injected constants use secrets "
                "and are not reproducible byte-for-byte.",
        "combos": summary,
    }, indent=2))
    print(f"\ntotal {time.time() - t_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
