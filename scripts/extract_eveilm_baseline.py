#!/usr/bin/env python3
"""
Extract the EVeilM-obfuscated variants of our attack-set contracts from the
De Rosa et al. "Seeing Through EVM Bytecode Obfuscation" artifact.

Why this works without running any obfuscator: the artifact's raw corpora are
byte-identical to our Phis1 and Honey malicious sets (3458/3458 and 546/546
contracts overlap), and each ``combo{n}.txt`` is line-aligned with the raw
file. So the obfuscated counterpart of one of our attack samples is just the
same line number in the combo file.

The artifact is a ~5.4 GB zip whose single member is itself a *stored*
(uncompressed) zip. We read the inner archive through a slice view over the
outer file, so nothing is unpacked to disk beyond the lines we keep (~90 MB).

Usage:
    python scripts/extract_eveilm_baseline.py \\
        --archive /path/to/obfuscation_sc_v3.zip

Output, per dataset, under data/baselines/eveilm/<dataset>/:
    combo01.txt .. combo15.txt   one line per attack-set sample, in attack-set
                                 order (so line i pairs with line i of the
                                 attack-set file)
    manifest.json                provenance, combo->technique mapping, the raw
                                 line index each sample came from, and
                                 per-combo extraction diagnostics
"""

import argparse
import hashlib
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.dataset_registry import PROJECT_ROOT
from core.eveilm_combos import ALL_COMBOS, label, techniques

INNER_MEMBER = "evm_obfuscation.zip"
BYTECODE_ROOT = "evm_obfuscation/data/bytecodes"

# our dataset name -> their corpus basename
DATASET_CORPUS = {
    "phishing1_PhishingHook": "malicious_phishing",
    # The Honeypot malicious set is fully covered by De Rosa's released
    # honeypot corpus. Phishing 2 is not (2.6% overlap): repaired baseline only.
    "honeypots_matched": "malicious_honeypots",
}

DEFAULT_ARCHIVE = None  # path to the De Rosa et al. artifact zip (obfuscation_sc_v3.zip)


# ---------------------------------------------------------------------------
# Reading the inner zip in place
# ---------------------------------------------------------------------------

class _Slice(io.RawIOBase):
    """Seekable read-only view over a byte range of a file."""

    def __init__(self, path, offset, size):
        self._f = open(path, "rb")
        self._offset = offset
        self._size = size
        self._pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self._pos = pos
        elif whence == io.SEEK_CUR:
            self._pos += pos
        else:
            self._pos = self._size + pos
        return self._pos

    def tell(self):
        return self._pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self._size - self._pos
        n = min(n, self._size - self._pos)
        if n <= 0:
            return b""
        self._f.seek(self._offset + self._pos)
        data = self._f.read(n)
        self._pos += len(data)
        return data

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)

    def close(self):
        try:
            self._f.close()
        finally:
            super().close()


def open_inner_zip(archive: Path) -> zipfile.ZipFile:
    """Open the nested evm_obfuscation.zip without extracting it."""
    outer = zipfile.ZipFile(archive)
    info = outer.getinfo(INNER_MEMBER)
    if info.compress_type != zipfile.ZIP_STORED:
        raise SystemExit(
            f"{INNER_MEMBER} is compressed (type {info.compress_type}); the "
            f"in-place slice trick needs it stored. Extract it manually first."
        )
    with open(archive, "rb") as fh:
        fh.seek(info.header_offset)
        header = fh.read(30)
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        data_offset = info.header_offset + 30 + name_len + extra_len
    view = io.BufferedReader(_Slice(archive, data_offset, info.compress_size), 1 << 20)
    return zipfile.ZipFile(view)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def normalize(line: str) -> str:
    s = line.strip().lower()
    return s[2:] if s.startswith("0x") else s


def is_hex(s: str) -> bool:
    return bool(s) and len(s) % 2 == 0 and all(c in "0123456789abcdef" for c in s)


def read_lines(zf: zipfile.ZipFile, member: str):
    """Stream a member's lines without holding the whole decoded blob twice."""
    with zf.open(member) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
            yield line.rstrip("\n").rstrip("\r")


def extract_dataset(zf, dataset, corpus, attack_path, indices_path, out_root, combos):
    print(f"\n=== {dataset} ===")

    attack = [normalize(l) for l in attack_path.read_text().splitlines() if l.strip()]
    print(f"  attack set        : {len(attack)} samples ({attack_path.name})")

    names = None
    if indices_path.exists():
        idx = json.loads(indices_path.read_text())
        if len(idx) >= len(attack):
            names = [f"testmal_{i:04d}" for i in idx[:len(attack)]]
            print(f"  sample names      : from {indices_path.name}")
    if names is None:
        names = [f"sample_{i}" for i in range(len(attack))]
        print(f"  sample names      : positional (no {indices_path.name})")

    # Map each attack sample onto its line number in their raw corpus.
    raw_member = f"{BYTECODE_ROOT}/raw/{corpus}.txt"
    raw_index = {}
    n_raw = 0
    for i, line in enumerate(read_lines(zf, raw_member)):
        s = normalize(line)
        if not s:
            continue
        n_raw += 1
        # Duplicates would make the mapping ambiguous; both corpora are unique.
        raw_index.setdefault(s, i)
    print(f"  their raw corpus  : {n_raw} contracts ({len(raw_index)} unique)")
    if len(raw_index) != n_raw:
        print(f"  WARNING: {n_raw - len(raw_index)} duplicate bytecodes; "
              f"first occurrence wins")

    missing = [n for n, bc in zip(names, attack) if bc not in raw_index]
    if missing:
        raise SystemExit(
            f"  {len(missing)} attack samples are absent from their corpus "
            f"(e.g. {missing[:3]}). Expected 100% overlap — refusing to emit a "
            f"partial baseline."
        )
    wanted = [raw_index[bc] for bc in attack]
    print(f"  mapped            : {len(wanted)}/{len(attack)} (100%)")

    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    want_set = set(wanted)
    per_combo = {}

    for combo in combos:
        member = f"{BYTECODE_ROOT}/obfuscated/EVeilM/{corpus}/combo{combo}.txt"
        picked = {}
        n_lines = 0
        for i, line in enumerate(read_lines(zf, member)):
            n_lines += 1
            if i in want_set:
                picked[i] = line.strip()

        if n_lines != n_raw:
            raise SystemExit(
                f"  combo{combo}: {n_lines} lines but raw has {n_raw} — files "
                f"are not line-aligned, extraction by index is unsafe."
            )

        rows = [picked[i] for i in wanted]
        n_bad = sum(1 for r in rows if not is_hex(normalize(r)))
        sizes = [len(normalize(r)) // 2 for r in rows if is_hex(normalize(r))]

        out_path = out_dir / f"combo{combo:02d}.txt"
        out_path.write_text("\n".join(rows) + "\n")

        digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
        per_combo[str(combo)] = {
            "label": label(combo),
            "techniques": techniques(combo),
            "file": out_path.name,
            "n_rows": len(rows),
            "n_non_hex": n_bad,
            "mean_bytes": round(sum(sizes) / len(sizes), 1) if sizes else None,
            "max_bytes": max(sizes) if sizes else None,
            "sha256": digest,
        }
        flag = f"  !! {n_bad} non-hex" if n_bad else ""
        print(f"    combo{combo:02d} {label(combo):<8} mean={per_combo[str(combo)]['mean_bytes']:>7} B "
              f"max={per_combo[str(combo)]['max_bytes']:>6} B{flag}")

    orig_sizes = [len(bc) // 2 for bc in attack]
    manifest = {
        "dataset": dataset,
        "source_archive": str(ARCHIVE),
        "source_corpus": raw_member,
        "obfuscator": "EVeilM",
        "attack_set_file": str(attack_path),
        "n_samples": len(attack),
        "original_mean_bytes": round(sum(orig_sizes) / len(orig_sizes), 1),
        "combo_encoding": "index is a 4-bit mask: 1=AddManip 2=FuncSigTransform "
                          "4=SpamJumpDest 8=JumpTransform (see core/eveilm_combos.py)",
        "sample_names": names,
        "raw_line_indices": wanted,
        "combos": per_combo,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"  wrote {len(combos)} combo files + manifest.json -> {out_dir}")


def main():
    global ARCHIVE
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE, required=True,
                        help="Path to obfuscation_sc_v3.zip")
    parser.add_argument("--datasets", default=",".join(DATASET_CORPUS),
                        help="Comma-separated dataset names to extract")
    parser.add_argument("--attack-set", default="common",
                        choices=["common", "per-classifier"],
                        help="'common' uses models/<ds>/test_common_correct_malicious.txt "
                             "(the shared attack set behind the paper's ASR table)")
    parser.add_argument("--classifier", default="opcode_histogram",
                        help="Only with --attack-set per-classifier")
    parser.add_argument("--out", default=None,
                        help="Output root (default: data/baselines/eveilm)")
    args = parser.parse_args()

    ARCHIVE = Path(args.archive)
    if not ARCHIVE.exists():
        raise SystemExit(f"Archive not found: {ARCHIVE}")

    out_root = Path(args.out) if args.out else PROJECT_ROOT / "data" / "baselines" / "eveilm"
    combos = list(ALL_COMBOS)

    print(f"archive : {ARCHIVE}")
    print(f"output  : {out_root}")
    zf = open_inner_zip(ARCHIVE)

    for dataset in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if dataset not in DATASET_CORPUS:
            raise SystemExit(
                f"No De Rosa corpus for '{dataset}'. Available: "
                f"{', '.join(DATASET_CORPUS)}. Other tasks would need EVeilM "
                f"run directly."
            )
        model_dir = PROJECT_ROOT / "models" / dataset
        if args.attack_set == "common":
            attack_path = model_dir / "test_common_correct_malicious.txt"
            indices_path = model_dir / "test_common_correct_indices.json"
        else:
            attack_path = model_dir / args.classifier / "test_correct_malicious.txt"
            indices_path = model_dir / args.classifier / "test_correct_indices.json"
        if not attack_path.exists():
            raise SystemExit(f"Attack set not found: {attack_path}")

        extract_dataset(zf, dataset, DATASET_CORPUS[dataset], attack_path,
                        indices_path, out_root, combos)

    print("\nDone.")


if __name__ == "__main__":
    main()
