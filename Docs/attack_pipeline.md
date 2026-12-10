# How one attack runs

For each malicious contract, the optimizer repeats this loop until the
classifier is fooled or the query budget runs out:

1. **Pick and apply a transform** to the current bytecode.
2. **Fix jump targets and check behavior.** A small built-in EVM runs the
   original and the new bytecode on the same inputs and compares the results
   (return data, reverts, storage writes, events, ether transfers). If they
   differ, the candidate is thrown away — it does **not** cost a query — and the
   loop tries again. The working bytecode is left unchanged on a rejected try.
3. **Query the classifier** with the finalized, deployable bytecode. If it says
   *benign*, that is a success; otherwise keep going.

Two consequences worth knowing:

- **The budget is counted in classifier queries**, not in transforms tried.
  A candidate that breaks behavior is a free retry (an attacker discards it
  locally). `random` and `mab` get 30 queries; `ga` gets 500 fitness
  evaluations. For `random` and `mab`, a cap of 20× the budget on local attempts stops the rare
  contract that almost no candidate passes; it counts as a failure.
- **Every reported evasion is valid and deployable by construction** — the
  classifier is only ever asked about bytecode that already passed the behavior
  check and the 24 KB size limit.

Each run records how it was configured in `summary.json`:

```json
"protocol": { "gate_mode": "before", "budget": "queries",
              "query_target": "finalized_deployable", "evm_backend": "native" }
```

## Checking behavior: the built-in EVM

The built-in EVM (`evm/mini_evm.py`) is a **fast filter**, not the final proof.
It is stateless (it stubs storage, external calls, and gas), so it catches the
common way a transform breaks a contract — a wrong jump — but it is an
approximation. The actual evidence that a sample preserves behavior comes from
**replaying past transactions on a fork of Ethereum** (see [replay.md](replay.md)).

There are two interchangeable backends for the built-in EVM, and they produce
identical results:

| backend | what it is | speed |
|---|---|---|
| `python` | the reference implementation | 1× |
| `native` | a Rust build of the same logic (`native/`) | ~10–18× faster |

The native backend is used automatically when installed and falls back to
Python otherwise. `evm_backend` in `summary.json` records which one ran. Build
it once per machine (one wheel works on Python 3.10+):

```bash
cd native && maturin build --release -i <python> && pip install target/wheels/*.whl
```

- `ZOLTRAAK_NO_NATIVE=1` forces the Python backend (for A/B checks).
- `ZOLTRAAK_REQUIRE_NATIVE=1` makes a missing native build a hard error instead
  of a silent fallback.

## Jump-target fixup (on by default)

Inserting bytes shifts every later instruction, so absolute jump targets must
be repaired. The default is the proof-checked fixup (`evm/proof_fixup.py`,
analysis in `evm/jump_analysis.py`). `install()` changes, inside the calling
process:

- transforms become insert-only: they never re-point a jump `PUSH` or a
  `CODECOPY` offset `PUSH` themselves;
- `JumpTracker` relocates exactly the `PUSH`es that `evm.jump_analysis` proved,
  on the clean original, to be jump targets or `CODECOPY` source offsets,
  following each instruction through the chain (no value-based guessing);
- byte ranges the original reads with `CODECOPY` are protected: no transform
  inserts into or rewrites them;
- `TrackedChain` accepts a bytecode only if `evm.jump_analysis.check()` proves
  it equivalent to the original; a bytecode that cannot be proven is rejected.

`install()` must run inside each worker process, and before the transform
modules are imported (`transforms/code_rewrite.py` imports a patched function
by name). `run_attack.py`, `run_attack_parallel.py` (in the worker),
`adv_generate.py` and `adv_evaluate_parallel.py` (in the worker) do this. Any
other script that runs an attack must call it the same way. Each run records
`"jump_fixup": "proof"` in `summary.json` (adversarial-training outputs record it too).

`--no-jump-fixup` turns it off and falls back to a value-based rule, which
treats a `PUSH` as a jump target whenever its value equals a `JUMPDEST` offset.
That rule can relocate a data constant by mistake, so it is not used for any
reported result.

## One gotcha: MAB must run single-worker

`mab` learns across contracts (its per-transform preferences carry over), so it
must run with **one worker**. Splitting it across workers creates independent
half-trained copies and lowers its score. Without `--workers`, the runner uses
one worker for `mab`; do not pass `--workers` to it by hand.
