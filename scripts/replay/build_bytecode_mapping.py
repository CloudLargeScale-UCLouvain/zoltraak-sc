"""
For each run directory under a results root, build a bytecode_mapping.json
that maps per-sample name -> {original_bytecode, final_bytecode, evasive}.

Sources:
  - results.json: per-sample metadata (name, evasive flag, sizes)
  - evasive_bytecodes.txt: one evasive bytecode per line, in the order
    evasive samples appear in results.json
  - samples_source (from summary.json): file listing original bytecodes,
    one per line; sample name testmal_<idx> maps to line <idx>

The emitted file lives next to results.json in each run directory.

Usage:
    python scripts/replay/build_bytecode_mapping.py results
    python scripts/replay/build_bytecode_mapping.py results --force
"""

import argparse
import json
import re
import sys
from pathlib import Path


SAMPLE_IDX_RE = re.compile(r"testmal_(\d+)")


def _resolve_path(path_str, project_root):
    """Resolve a remote-absolute path against the local project root."""
    p = Path(path_str)
    parts = p.as_posix().split("zoltraak-sc/", 1)
    if len(parts) == 2:
        return project_root / parts[1]
    if p.is_absolute():
        return p
    return project_root / p


def load_original_bytecodes(samples_source, project_root):
    """
    Load original bytecodes in the order they appear in the attack's samples
    file (typically test_common_correct_malicious.txt), plus the
    testmal index for each position (from test_common_correct_indices.json).

    Returns a dict: {testmal_index -> bytecode}. Names in results.json use
    the testmal index from the original test_malicious file, not the
    position in the filtered common file — so we index by that.
    """
    src = _resolve_path(samples_source, project_root)
    try:
        if not src.exists():
            return None
        with open(src) as f:
            bytecodes_by_position = [line.strip() for line in f if line.strip()]
    except (PermissionError, OSError):
        return None

    # Find the companion indices file. The attack emits names of the form
    # f"testmal_{idx:04d}" where idx = indices[position]. The indices file
    # lives next to the samples file and shares its stem, with the trailing
    # "_malicious.txt" replaced by "_indices.json".  This handles both
    # naming schemes:
    #   test_correct_malicious.txt        -> test_correct_indices.json
    #   test_common_correct_malicious.txt -> test_common_correct_indices.json
    # The index file must match the sample file (the fallback below assumes testmal_NNNN == position NNNN, which is
    # wrong whenever the indices are a non-identity permutation — e.g. a
    # filtered correct set that skips misclassified samples).
    idx_name = src.name.replace("_malicious.txt", "_indices.json")
    idx_candidates = [src.parent / idx_name,
                      src.parent / "test_common_correct_indices.json"]
    indices = None
    for idx_path in idx_candidates:
        try:
            with open(idx_path) as f:
                indices = json.load(f)
            break
        except (FileNotFoundError, PermissionError, OSError):
            continue
    if indices is None:
        # Fallback: assume testmal_NNNN == position NNNN.
        return {i: bc for i, bc in enumerate(bytecodes_by_position)}

    if len(indices) < len(bytecodes_by_position):
        return None
    return {indices[pos]: bc for pos, bc in enumerate(bytecodes_by_position)}


def build_mapping(run_dir, project_root):
    """Build the mapping file for one run directory. Returns (ok, reason)."""
    summary_path = run_dir / "summary.json"
    results_path = run_dir / "results.json"
    evasive_bc_path = run_dir / "evasive_bytecodes.txt"

    if not summary_path.exists() or not results_path.exists():
        return False, "missing summary.json or results.json"

    summary = json.loads(summary_path.read_text())
    results = json.loads(results_path.read_text())

    samples_source = summary.get("samples_source")
    if not samples_source:
        return False, "no samples_source in summary"

    originals = load_original_bytecodes(samples_source, project_root)
    if originals is None:
        return False, f"cannot resolve samples_source: {samples_source}"

    # Load evasive bytecodes (one per line)
    evasive_bcs = []
    if evasive_bc_path.exists():
        with open(evasive_bc_path) as f:
            evasive_bcs = [line.strip() for line in f if line.strip()]

    mapping = {}
    evasive_cursor = 0
    for r in results:
        name = r.get("name")
        if not name:
            continue

        # Names are "testmal_NNNN" where NNNN is the sample's index in the
        # original test_malicious file (NOT its position in the filtered
        # common file). load_original_bytecodes returns a dict keyed by that
        # testmal index, so this lookup is correct even when the common file
        # skips samples that some classifier misclassifies.
        m = SAMPLE_IDX_RE.match(name)
        if m:
            idx = int(m.group(1))
            original = originals.get(idx) if isinstance(originals, dict) \
                else (originals[idx] if idx < len(originals) else None)
        else:
            original = None

        evasive = bool(r.get("evasive"))
        final = None
        if evasive and evasive_cursor < len(evasive_bcs):
            final = evasive_bcs[evasive_cursor]
            evasive_cursor += 1

        mapping[name] = {
            "evasive": evasive,
            "original_bytecode": original,
            "final_bytecode": final,
        }

    out_path = run_dir / "bytecode_mapping.json"
    out_path.write_text(json.dumps(mapping, indent=2))
    return True, f"{len(mapping)} samples, {evasive_cursor} evasive"


def main():
    parser = argparse.ArgumentParser(
        description="Build per-run bytecode_mapping.json linking original to evasive bytecodes"
    )
    parser.add_argument("results_dir", type=str,
                        help="Root directory containing dataset/classifier/run_* subfolders")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing bytecode_mapping.json files")
    args = parser.parse_args()

    root = Path(args.results_dir)
    if not root.is_dir():
        print(f"Error: {root} is not a directory", file=sys.stderr)
        return 1

    # Locate project root (three levels above scripts/dataset/)
    project_root = Path(__file__).resolve().parent.parent.parent

    n_ok = 0
    n_skip = 0
    n_fail = 0
    for summary_path in sorted(root.rglob("summary.json")):
        run_dir = summary_path.parent
        out_path = run_dir / "bytecode_mapping.json"
        if out_path.exists() and not args.force:
            n_skip += 1
            continue

        ok, reason = build_mapping(run_dir, project_root)
        rel = run_dir.relative_to(root)
        if ok:
            print(f"  OK   {rel}  [{reason}]")
            n_ok += 1
        else:
            print(f"  SKIP {rel}  [{reason}]", file=sys.stderr)
            n_fail += 1

    print(f"\nDone: {n_ok} written, {n_skip} skipped (exists), {n_fail} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
