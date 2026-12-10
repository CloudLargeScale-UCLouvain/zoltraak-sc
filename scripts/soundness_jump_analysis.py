#!/usr/bin/env python3
"""Dynamic soundness test for evm/jump_analysis.analyse().

Runs each original contract in the local EVM on deterministic calldata (every
dispatcher selector with zero and pseudo-random arguments, plus empty calldata)
and checks every executed step against the static analysis:
  - the instruction is in `reached`;
  - the stack height lies within [h_min, h_max];
  - a taken JUMP/JUMPI goes to a target in `site_targets` for that site, unless
    the site is listed in `unknown_jumps`.
Any violation means the analysis is unsound. Output: one JSON line per contract.
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_contract(job):
    ds, idx, h = job
    from evm.disassembler import disassemble
    from evm.jump_analysis import analyse
    from evm.mini_evm import EVM, Halt, dispatcher_selectors, _det_random_arg_calldatas
    an = analyse(h)
    pc2i = {ins.offset: i for i, ins in enumerate(disassemble(h))}
    code = bytes.fromhex(h)
    sels = dispatcher_selectors(h)
    cds = [b""] + [s + b"\x00" * 64 for s in sels] + _det_random_arg_calldatas(sels, 2, tag=b"sound")
    steps = 0
    bad = []
    for cd in cds:
        evm = EVM(code, cd, max_steps=100000, trace=True)
        try:
            evm.run()
        except Halt:
            pass
        except Exception:
            pass
        tr = evm.trace
        for k, (pc, op, st) in enumerate(tr):
            steps += 1
            i = pc2i.get(pc)
            if i is None or i not in an.reached:
                bad.append(("unreached", pc)); break
            if len(st) < an.h_min.get(i, 0):
                bad.append(("below h_min", pc, len(st), an.h_min.get(i))); break
            hm = an.h_max.get(i)
            if hm is not None and len(st) > hm:
                bad.append(("above h_max", pc, len(st), hm)); break
            taken = op == 0x56 or (op == 0x57 and len(st) >= 2 and st[-2] != 0)
            if taken and len(st) >= 1 and i not in an.unknown_jumps:
                if st[-1] not in an.site_targets.get(i, set()):
                    bad.append(("jump target not allowed", pc, st[-1])); break
        if len(bad) >= 3:
            break
    return {"dataset": ds, "idx": idx, "calldatas": len(cds), "steps": steps,
            "violations": bad[:3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    jobs = []
    for ds in args.datasets:
        lines = [l.strip() for l in open(ROOT / "models" / ds / "test_common_correct_malicious.txt") if l.strip()]
        jobs += [(ds, i, h.lower().removeprefix("0x")) for i, h in enumerate(lines[:args.limit])]
    with Pool(args.workers) as pool, open(args.out, "w") as f:
        for rec in pool.imap_unordered(run_contract, jobs):
            f.write(json.dumps(rec) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
