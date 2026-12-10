# Optimizers

Three optimizer algorithms: `random`, `mab`, `ga`. `ga` is run with soft-label
(`ga_soft`) and hard-label (`ga_hard`) feedback, which gives four settings. The
source modules are under `agents/`; each calls `classifier.predict(bytecode)`
and nothing else (no weights, no gradients, no training data).

| Algorithm | Module | Strategy | Budget |
|-----------|--------|----------|--------|
| `random` | `random_agent.py` | Uniform pick over feasible transforms. | 30 steps |
| `mab`    | `mab_agent.py` | Thompson sampling on a Beta posterior per transform. Action minimization removes redundant transforms after evasion (Song et al., MAB-Malware). | 30 steps |
| `ga`     | `ga_agent.py` | Population-based search ($p = 30$, $L = 30$, 10% elitism). `ga_soft` uses confidence as fitness; `ga_hard` uses the binary label. | 500 evaluations |

The budget is counted in **classifier queries**, not transforms tried: a
candidate that would break behavior or exceed EIP-170 (24 KB) is rejected
locally and does not consume a query. See
[attack_pipeline.md](attack_pipeline.md) for the full loop.

`ga` builds every candidate from the original bytecode; `random` and `mab`
apply one transform per step to the current bytecode. `ga` reseeds per sample
from the run seed (`--seed`). Only `mab` learns across contracts, so it must run
with one worker.

## Hard-label (decision-only) feedback

`--hard-label` wraps the classifier in `HardLabelClassifier`
(`classifiers/base.py`), which returns only the binary label
(`confidence = 1.0` if malicious, `0.0` if benign). `random` and `mab` are
unaffected, as they use only the label. `ga --hard-label` is the `ga_hard`
setting; without the flag it is `ga_soft`.

Run directories are named `run_XXX_<algorithm>_<soft|hard>`, where the suffix
records whether `--hard-label` was set. The four settings on disk are
`random_soft`, `mab_soft`, `ga_soft`, `ga_hard`.

## Run one attack

```bash
python scripts/run_attack_parallel.py --dataset phishing1_PhishingHook \
    --classifier opcode_histogram --agent mab --max-steps 30 --seed 42
```

`--no-minimize` disables MAB's post-evasion minimization. The full grid is
`scripts/attack-resume.sh`, which runs `random mab ga ga_hard` (see
[tutorial.md](tutorial.md)).
