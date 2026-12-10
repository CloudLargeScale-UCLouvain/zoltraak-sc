"""Static guard: no in-place mutation of Instruction fields.

``evm.disassembler.recompute_offsets`` reuses an Instruction object unchanged
when its offset is already correct (change C3). That is sound ONLY because
Instruction fields (offset/opcode/operand) are never mutated in place anywhere —
a reused object may be shared with another list, so mutating it would silently
corrupt an unrelated list.

We deliberately do NOT use ``@dataclass(frozen=True)`` to enforce this, because
frozen routes every field assignment through ``object.__setattr__`` in
``__init__`` and measured ~1.75× slower on the allocation-heavy disasm/recompute
path (millions of Instruction allocations per attack run). Instead this test
enforces the invariant statically, at zero runtime cost: it AST-parses every
module under evm/, transforms/, and agents/ and fails if any assignment targets
``<something>.offset``, ``<something>.opcode``, or ``<something>.operand`` where
the object is NOT ``self`` (a genuine dataclass __init__ / method on a *different*
class is the only legitimate use, and those all assign to ``self``).

If this test ever fails, either the mutation is a real bug (fix it) or the field
name collides with an unrelated object's attribute of the same name — in which
case add that object to ``_ALLOWED_TARGETS`` with a justification.
"""
import ast
from pathlib import Path

import pytest

_GUARDED_FIELDS = {"offset", "opcode", "operand"}
_ROOTS = ("evm", "transforms", "agents")

# Attribute owners that are allowed to be assigned .offset/.opcode/.operand even
# though they are not `self` — none today. Add "(module, lineno)"-justified
# entries here only for a genuine non-Instruction object with a colliding field.
_ALLOWED_TARGETS: set = set()


def _project_root() -> Path:
    # transforms/tests/<this file> -> project root is two parents up from transforms/
    return Path(__file__).resolve().parents[2]


def _iter_py_files():
    root = _project_root()
    for sub in _ROOTS:
        base = root / sub
        if not base.exists():
            continue
        for p in base.rglob("*.py"):
            if "__pycache__" in p.parts or "/tests/" in p.as_posix():
                continue
            yield p


def _target_owner_is_self(node: ast.Attribute) -> bool:
    """True if the assignment target is ``self.<field>``."""
    return isinstance(node.value, ast.Name) and node.value.id == "self"


def _violations_in(path: Path):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    out = []
    for node in ast.walk(tree):
        # Assignment / augmented / annotated targets
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        else:
            continue
        for t in targets:
            if isinstance(t, ast.Attribute) and t.attr in _GUARDED_FIELDS:
                if not _target_owner_is_self(t):
                    owner = getattr(t.value, "id", type(t.value).__name__)
                    if (path.name, node.lineno) in _ALLOWED_TARGETS:
                        continue
                    out.append((node.lineno, owner, t.attr))
    return out


def test_no_in_place_instruction_field_mutation():
    offenders = []
    for path in _iter_py_files():
        for lineno, owner, field in _violations_in(path):
            offenders.append(f"{path}:{lineno}  {owner}.{field} = ...")
    assert not offenders, (
        "In-place assignment to an Instruction field on a non-`self` target found. "
        "recompute_offsets' object reuse assumes Instructions are never mutated in "
        "place; fix the mutation (build a new Instruction) or, if this is an "
        "unrelated object with a colliding field name, allow-list it in "
        "_ALLOWED_TARGETS.\n  " + "\n  ".join(offenders)
    )


def test_guard_actually_detects_a_violation(tmp_path):
    """Sanity: the AST guard flags a real `x.offset = ...` on a non-self target."""
    sample = tmp_path / "mod.py"
    sample.write_text("def f(x):\n    x.offset = 5\n")
    assert _violations_in(sample) == [(2, "x", "offset")]
    # and does NOT flag self-assignment (legitimate dataclass/method use)
    ok = tmp_path / "ok.py"
    ok.write_text("class C:\n    def __init__(self):\n        self.offset = 0\n")
    assert _violations_in(ok) == []
