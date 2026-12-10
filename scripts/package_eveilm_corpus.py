#!/usr/bin/env python3
"""Turn a raw `generate_eveilm_corrected.py` output directory into a corpus the
evaluator can read.

The generator writes a manifest describing *how* it ran (source file, repair
flags, per-combo byte deltas). `run_baseline_eveilm.py` needs a different thing:
which dataset this is, which attack set the rows are aligned to, and the sample
names to key per-contract results by. This script merges the two, so a generated corpus
looks like the ones in data/baselines/.

Usage:
    scripts/package_eveilm_corpus.py \
        --src   data/baselines/eveilm_fixed/honeypots_matched \
        --dataset honeypots_matched
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True,
                    help="Directory holding combo01..15.txt and the generator manifest")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--generated-on", default="")
    args = ap.parse_args()

    src = Path(args.src)
    gen = json.loads((src / "manifest.json").read_text())

    model_dir = PROJECT_ROOT / "models" / args.dataset
    attack_path = model_dir / "test_common_correct_malicious.txt"
    contracts = [l.strip() for l in attack_path.read_text().splitlines() if l.strip()]
    n = len(contracts)

    # The generator is line-aligned to the attack set; refuse to label a corpus
    # that is not, since every downstream per-sample result keys off that.
    if gen.get("n_contracts") != n:
        raise SystemExit(f"generator ran on {gen.get('n_contracts')} contracts, "
                         f"attack set has {n} — not the same corpus")
    for combo in range(1, 16):
        rows = (src / f"combo{combo:02d}.txt").read_text().splitlines()
        if len(rows) != n:
            raise SystemExit(f"combo{combo:02d} has {len(rows)} rows, expected {n}")

    indices = json.loads((model_dir / "test_common_correct_indices.json").read_text())
    if isinstance(indices, dict):
        indices = indices.get("indices", indices.get("test_indices"))
    names = [f"testmal_{i:04d}" for i in indices]
    if len(names) != n:
        raise SystemExit(f"{len(names)} sample names for {n} contracts")

    repairs = []
    if gen.get("repair_applied"):
        repairs.append("link_jumpdest_push() restored")
    if gen.get("funcsig_offbytwo_fixed"):
        repairs.append("func_sig_transformer off-by-two fixed")

    manifest = {
        "dataset": args.dataset,
        "obfuscator": "EVeilM (De Rosa fork, repaired)" if repairs
                      else "EVeilM (De Rosa fork, as released)",
        "attack_set_file": str(attack_path),
        "n_samples": n,
        "repair_applied": bool(gen.get("repair_applied")),
        "repairs": repairs,
        "generated_on": args.generated_on,
        "seed": gen.get("seed"),
        "note": gen.get("note", ""),
        "combos": gen.get("combos", {}),
        "sample_names": names,
    }
    (src / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{args.dataset}: {n} contracts, 15 combos, repairs={repairs or 'none'}")
    print(f"  -> {src / 'manifest.json'}")


if __name__ == "__main__":
    main()
