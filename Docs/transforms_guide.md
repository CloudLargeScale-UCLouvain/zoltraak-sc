# Transforms Guide

12 active transforms (see `conf/config.ini`). Three categories:

- **Dead-code injection** (3) — unreachable payload wrapped in `PUSH2 JUMP … JUMPDEST`. Original bytes preserved verbatim.
- **Transparent insertion** (5) — reachable but never-branching / stack-neutral opcodes inserted at instruction boundaries.
- **Code rewriting** (4) — executed instructions replaced with sequences computing the same result.

All transforms call `evm/insertion.py`, which enforces:

- insertion only at instruction boundaries (never inside `PUSH` operands),
- EIP-170 deployability (24 KB).

With the default proof-checked fixup (`evm/proof_fixup.py`), transforms are
insert-only: jump targets and `CODECOPY` offsets are relocated by
`JumpTracker` from the analysis of the clean original, byte ranges read by
`CODECOPY` are protected, and a chain is kept only if `evm.jump_analysis.check()`
proves it equivalent to the original (see [attack_pipeline.md](attack_pipeline.md)).
Called outside an attack script, `apply()` uses the older value-based fixup in
`evm/insertion.py` unless `evm.proof_fixup.install()` was called first.

```python
from transforms.base import get_transform
t = get_transform("PUSH_POP_PADDING")
new_bytecode, record = t.apply(bytecode_hex, budget=1000)
# Deterministic replay
same_bytecode, _ = t.apply(bytecode_hex, record=record)
```

## Catalog


| Name | Category | File | Mechanism |
|------|----------|------|-----------|
| `PUSH_POP_PADDING` | dead-code | `nop_injection.py` | Up to 5 sleds of 20 `PUSH1 <r> POP` pairs in unreachable blocks. |
| `OPCODE_MIMICRY` | dead-code | `opcode_mimicry.py` | Inject opcodes under-represented vs. the benign opcode profile (`models/benign_mean.npy`). Budget-adaptive. |
| `BYTE_MIMICRY` | dead-code | `byte_mimicry.py` | Same idea on the raw byte profile (`models/benign_byte_mean.npy`). Budget-adaptive. |
| `FAKE_BRANCH` | insertion | `cfg_obfuscation.py` | 24 fake `JUMPDEST`s + 12 never-taken `JUMPI` links (`PUSH1 00; PUSH2 <addr>; JUMPI`). |
| `JUMPDEST_SCATTER` | insertion | `jumpdest_scatter.py` | 30 single-byte `JUMPDEST` insertions at instruction boundaries. |
| `SENSITIVE_GUARD` | insertion | `sensitive_dilution.py` | Wraps each `SELFDESTRUCT` / `DELEGATECALL` with a never-firing `JUMPI` access-control guard. |
| `SENSITIVE_DILUTION` | insertion | `sensitive_dilution.py` | `SENSITIVE_GUARD` plus a benign shadow block (RETURN, REVERT, STOP, CALLER, PUSH20). |
| `LIVE_NOPS` | insertion | `live_nops.py` | Insert one of five 2-byte stack-neutral sequences (`DUP1 POP`, `ADDRESS POP`, `CALLDATASIZE POP`, `CODESIZE POP`, `GAS POP`) at every safe live-code position. Budget-adaptive. |
| `ADD_REWRITE` | code rewrite | `code_rewrite.py` | Replace each `ADD` with a 10-opcode two's-complement sequence (`a + b = a - (-b)`). |
| `SELECTOR_SPLIT` | code rewrite | `code_rewrite.py` | Split each 4-byte function selector constant into `PUSH4 a; PUSH4 b; ADD` (`a + b = sig`). |
| `JUMP_SPLIT` | code rewrite | `code_rewrite.py` | Split each `PUSHn <addr> JUMPI` into `PUSHn <addr-r>; PUSH1 r; ADD; JUMPI`. |
| `PUSH_EXTEND` | code rewrite | `code_rewrite.py` | Zero-extend `PUSHn` → `PUSH(n+1)` (`PUSH1 0xFF` → `PUSH2 0x00FF`). |

## Tests

```bash
. .venv/bin/activate
python -m pytest transforms/tests/test_transforms.py -v
```

Each test verifies: deterministic replay, EIP-170 compliance, valid jump targets after the transform (on real samples), and the per-transform invariant (e.g. operand value preserved for `PUSH_EXTEND`, stack neutrality for `LIVE_NOPS`).

## Adding a transform

1. Add a `@register class MyTransform(BaseTransform)` in a new file under `transforms/`.
2. Import the module in `transforms/base.py::get_all_transforms()`.
3. Add the name to the `[TRANSFORMS] active` list in `conf/config.ini`.
4. Add tests under `transforms/tests/`.
