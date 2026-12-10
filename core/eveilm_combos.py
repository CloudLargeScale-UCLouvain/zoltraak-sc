"""
EVeilM obfuscation-combination numbering used by De Rosa et al.

The "Seeing Through EVM Bytecode Obfuscation" artifact ships pre-generated
obfuscated bytecodes as ``combo1.txt`` .. ``combo15.txt``, but never documents
what each index means. The index is a 4-bit mask over EVeilM's four
techniques:

    bit 0 (1) -> AddManip           (rewrite ADD via stack manipulation)
    bit 1 (2) -> FuncSigTransform   (split the 4-byte selector into two PUSHes)
    bit 2 (4) -> SpamJumpDest       (inject 18 stray JUMPDESTs)
    bit 3 (8) -> JumpTransform      (split jump targets, recombined via ADD)

so ``combo11`` = 0b1011 = AddManip + FuncSigTransform + JumpTransform.

Recovered by size-additivity analysis over the shipped corpora, with three
independent confirmations:

  * Per-combo mean bytecode size is additive in the four single-technique
    deltas. Residuals are below 3 B for 11 of 15 combos; the four combos
    holding both FuncSigTransform and JumpTransform ({10, 11, 14, 15}) share a
    consistent -18 to -21 B interaction, as both rewrite the same dispatcher
    jumps and the second to run finds fewer targets.
  * SpamJumpDest alone costs exactly +18.0 B/contract, matching
    ``NB_JUMPDEST_SPAM = 18`` in the EVeilM source, and inserts exactly 18
    JUMPDEST opcodes in 67 of 67 honeypot contracts.
  * combo1 takes the phishing corpus from 4709 B to 5062 B, reproducing the
    "4,708 -> 5,061" figure in the paper's Section III-C.

Always compute size statistics **paired** — over the contracts a configuration
actually emitted bytecode for, against those same contracts' originals. 12.9% of
Phis1 rows are a 15-character ``<<PLACEHOLDER>>`` marker instead of bytecode,
and they are the *large* contracts. Averaging over all rows makes
FuncSigTransform look like it shrinks bytecode by ~25%; paired, it *adds* ~3 B.
The "18-25% reduction" the paper reports for FuncSigTransform-dominated
configurations appears to be that same artifact.

Note on citation: refer to these by technique set, not by the paper's "E<n>"
labels. The paper's prose lists E1/E4/E9/E13 as the AddManip-inflating
configurations, but ``combo4`` is SpamJumpDest alone (+18 B, no inflation), so
the E-numbering in their tables does not map 1:1 onto the shipped file names.
The file numbering above is the one we verified.
"""

from typing import Dict, List

# bit value -> EVeilM technique name
TECHNIQUES: Dict[int, str] = {
    1: "AddManip",
    2: "FuncSigTransform",
    4: "SpamJumpDest",
    8: "JumpTransform",
}

BITS = (1, 2, 4, 8)

# Short single-letter codes, matching the legend of the paper's Table 2
# (A -> AddManip, F -> FuncSigTransform, S -> SpamJumpDest, J -> JumpTransform).
CODES: Dict[int, str] = {1: "A", 2: "F", 4: "S", 8: "J"}

ALL_COMBOS: List[int] = list(range(1, 16))

# The maximal configuration: all four techniques, i.e. EVeilM at full strength.
FULL_COMBO = 15


def techniques(combo: int) -> List[str]:
    """Return the EVeilM technique names enabled by ``combo`` (1..15)."""
    _check(combo)
    return [TECHNIQUES[b] for b in BITS if combo & b]


def label(combo: int) -> str:
    """Return a compact label, e.g. ``A+F+J`` for combo 11."""
    _check(combo)
    return "+".join(CODES[b] for b in BITS if combo & b)


def _check(combo: int) -> None:
    if not isinstance(combo, int) or not 1 <= combo <= 15:
        raise ValueError(f"combo must be an integer in 1..15, got {combo!r}")


def parse_combo_arg(arg: str) -> List[int]:
    """Parse a ``--combos`` CLI value: ``all`` or a comma-separated list."""
    if arg is None or arg.strip().lower() in ("all", ""):
        return list(ALL_COMBOS)
    out = []
    for part in arg.split(","):
        part = part.strip()
        if not part:
            continue
        combo = int(part)
        _check(combo)
        out.append(combo)
    return out
