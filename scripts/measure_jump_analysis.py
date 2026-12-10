#!/usr/bin/env python3
"""Measure how often the proof check in evm/jump_analysis.py rejects transforms.

For every attack-set contract of each dataset:
  1. analyse() the clean original (category, time).
  2. single steps: apply each active transform once to the original, relocate
     the proven jump targets with JumpTracker, run check(). Accept / reject.
  3. one random chain: up to --chain-attempts transform attempts, keeping only
     accepted steps (as an attack agent would), to see how acceptance composes.

Transforms run insert-only (the insertion module's jump finder returns an empty
set, as under the proof-checked fixup); only JumpTracker moves jump targets.
Nothing here changes the attack code. Output: one JSON line per contract.

Usage:
  python scripts/measure_jump_analysis.py --datasets ponzi rug_pull --out out.jsonl --workers 32
"""
import argparse, json, os, random, sys, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _init():
    import evm.insertion as ins
    ins._find_jump_push_indices = lambda insts: set()   # insert-only transforms


def _apply(t, code, budget):
    from evm.insertion import capture_chain_step
    with capture_chain_step() as cap:
        new, _ = t.apply(code, budget=budget)
    return new, cap


def _trial(an, original, tracker, f2o, cap, new_hex):
    """Step a copy of the tracker over one transform output; return
    (reason or None, trial_tracker, trial_f2o)."""
    from evm.disassembler import disassemble
    from evm.jump_analysis import check
    from evm.validator import EVM_MAX_SIZE
    n_new = len(disassemble(new_hex))
    tr = tracker.clone()
    try:
        tr.step(cap, n_new)
        final = tr.finalize(new_hex)
    except Exception as e:
        return f"tracker: {type(e).__name__}", None, None
    if len(final) // 2 > EVM_MAX_SIZE:
        return "too_big", None, None
    step = cap.orig_idx if cap.orig_idx is not None else list(range(n_new))
    new_f2o = [None if o is None else f2o[o] for o in step]
    return check(an, original, final, new_f2o), tr, new_f2o


def run_contract(job):
    ds, idx, original, names, chain_attempts, seed = job
    from evm.disassembler import disassemble
    from evm.jump_analysis import analyse
    from evm.jump_tracker import JumpTracker
    from evm.validator import EVM_MAX_SIZE
    from transforms.base import get_all_transforms

    rec = {"dataset": ds, "idx": idx, "bytes": len(original) // 2}
    t0 = time.time()
    an = analyse(original)
    rec["analysis_s"] = round(time.time() - t0, 3)
    rec.update(category=an.category(), n_reloc=len(an.reloc), n_protected=len(an.protected),
               n_bad_dests=len(an.bad_dests), n_unknown_jumps=len(an.unknown_jumps),
               freeze_code=sorted(an.freeze_code), n_copy_ranges=len(an.copy_ranges),
               ext_unknown_addr=an.ext_unknown_addr, delegatecalls=an.delegatecalls)

    insts = disassemble(original)
    jd = {x.offset: i for i, x in enumerate(insts) if x.opcode == 0x5B}
    vals = {i: int((x.operand or "0"), 16) for i, x in enumerate(insts)}

    def fresh_tracker():
        tr = JumpTracker(insts)
        tr.links = {p: [jd[vals[p]], 0] for p in an.reloc}
        return tr

    transforms = get_all_transforms(active=names)
    identity = list(range(len(insts)))

    # 2. single steps from the original
    single = {}
    for t in transforms:
        budget = EVM_MAX_SIZE - len(original) // 2
        try:
            new, cap = _apply(t, original, budget)
        except Exception as e:
            single[t.name] = f"apply_error: {type(e).__name__}"
            continue
        if not new or new == original:
            single[t.name] = "no_change"
            continue
        reason, _, _ = _trial(an, original, fresh_tracker(), identity, cap, new)
        single[t.name] = "accept" if reason is None else reason
    rec["single"] = single

    # 3. one random chain, rejected steps are skipped
    rng = random.Random(seed * 1000003 + idx)
    tracker, f2o, cur = fresh_tracker(), identity, original
    accepted = rejected = other = 0
    reasons = {}
    for _ in range(chain_attempts):
        t = transforms[rng.randrange(len(transforms))]
        budget = EVM_MAX_SIZE - len(cur) // 2
        try:
            new, cap = _apply(t, cur, budget)
        except Exception:
            other += 1
            continue
        if not new or new == cur:
            other += 1
            continue
        reason, tr, nf = _trial(an, original, tracker, f2o, cap, new)
        if reason is None:
            accepted += 1
            tracker, f2o, cur = tr, nf, new
        else:
            rejected += 1
            key = f"{t.name}: {reason.split(' at push')[0].split(' push ')[0]}"
            reasons[key] = reasons.get(key, 0) + 1
    rec["chain"] = {"attempts": chain_attempts, "accepted": accepted,
                    "rejected": rejected, "no_op_or_error": other, "reasons": reasons}
    rec["total_s"] = round(time.time() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None, help="contracts per dataset")
    ap.add_argument("--chain-attempts", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from core.config import Config
    names = Config.active_transforms()
    jobs = []
    for ds in args.datasets:
        lines = [l.strip() for l in open(ROOT / "models" / ds / "test_common_correct_malicious.txt")
                 if l.strip()]
        for i, h in enumerate(lines[:args.limit]):
            jobs.append((ds, i, h.lower().removeprefix("0x"), names, args.chain_attempts, args.seed))

    done = 0
    with Pool(args.workers, initializer=_init) as pool, open(args.out, "w") as f:
        for rec in pool.imap_unordered(run_contract, jobs):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(jobs)}", flush=True)
    print(f"wrote {args.out} ({done} contracts)")


if __name__ == "__main__":
    main()
