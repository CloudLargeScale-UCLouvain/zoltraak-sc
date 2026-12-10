# Tutorial

End-to-end walkthrough.

## 1. Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## 2. Datasets

Five datasets under `datasets/`. Each holds `train_{benign,malicious}_<short>.txt`
and `test_{benign,malicious}_<short>.txt`, one hex bytecode per line. Sources
and citations are in [README.md](../README.md#datasets).

For the four tasks other than Phishing 1, the benign set is an equal-sized draw
from a pool of Etherscan contracts (2015 to 2023), matched to the malicious set on
compiler era (the range of solc versions, inferred from the bytecode metadata
format).

The upstream sources are not disjoint: the Honeypot (HoneyBadger) and Rug pull
(SoK) malicious sets share 245 contracts, kept in both tasks with the same
`malicious=1` label. Each task is trained and evaluated on its own split.

## 3. Train classifiers

Trained weights ship under `models/<dataset>/<classifier>/`, so this step is
only needed to retrain from scratch or to add a classifier.

```bash
# All six classifiers on one dataset
python scripts/train_classifiers.py --dataset phishing1 --classifier all

# A single classifier
python scripts/train_classifiers.py --dataset ponzi --classifier opcode_histogram

# One classifier across all five datasets
bash scripts/train-all.sh forta_ngram
```

Outputs save to `models/<dataset>/<classifier>/`: weights (`*.joblib`,
`*_final.pth`, `model.pt`), per-fold checkpoints, `metrics.json`,
and `test_correct_malicious.txt`.

## 4. Build the attack pool

Run steps 4 and 5 on CPU: on a GPU a few borderline predictions flip. `build_sample_mapping.py` and the grid scripts set `CUDA_VISIBLE_DEVICES=""`
themselves; export it yourself before calling the attack runners directly.

Per-classifier pool of correctly classified malicious test samples:

```bash
python scripts/build_sample_mapping.py --dataset phishing1
```

Six-classifier intersection (the shared attack set):

```bash
python scripts/compute_intersection.py --dataset phishing1
```

## 5. Run an attack

The main runner is `run_attack_parallel.py`. It attacks the shared attack set
(`models/<dataset>/test_common_correct_malicious.txt`) and seeds sample `i` with
`seed + i`, so the result does not depend on `--workers`:

```bash
python scripts/run_attack_parallel.py \
    --dataset phishing1 \
    --classifier opcode_histogram \
    --agent ga --workers 14 --seed 42
```

For `mab`, leave out `--workers`: it then runs with one worker, as it must,
because it learns across samples.

`scripts/run_attack.py` is a single-process runner for debugging. It attacks the
classifier's own pool (`models/<dataset>/<classifier>/test_correct_malicious.txt`)
with one seed for the whole run, so its numbers differ from `run_attack_parallel.py`'s:

```bash
python scripts/run_attack.py \
    --dataset phishing1 \
    --classifier opcode_histogram \
    --agent mab --max-steps 30 --seed 42
```

The full grid (5 datasets × 6 classifiers × 4 optimizer settings × 3 seeds) is
`bash scripts/attack-resume.sh <workers> --seed <seed>` for seeds 42, 43, 44. It
skips cells that already have a completed run, so it can be re-invoked after an
interruption.

## 6. Output layout

Each run lands at `results/<dataset>/<classifier>/run_XXX_<agent>_<soft|hard>/`.
The `_soft` / `_hard` suffix records the **feedback mode** of the run, not
whether the agent uses the confidence signal: Random and MAB ignore
confidence regardless of the suffix, and only the `ga` agent behaves
differently between `_soft` and `_hard`.

| File | Contents |
|------|----------|
| `summary.json` | `n_samples`, `n_evasions`, `evasion_rate`, `agent`, `classifier`, `dataset`, `seed`, `hard_label`, `elapsed_seconds`. |
| `results.json` | One entry per sample: `name = testmal_<idx>`, `evasive`, `steps`, `confidence_history`, `transforms_applied`, `budget_used_pct`. |
| `evasive_bytecodes.txt` | One evasive bytecode per line, in the order evasive samples appear in `results.json`. |

## 7. Python API

```python
from evm.proof_fixup import install
install()   # the proof-checked jump fixup, as in the attack runners

from classifiers.factory import Classifier
from core.dataset_registry import model_kwargs_for
from transforms.base import get_all_transforms
from agents.base import create_agent
from core.config import Config

kwargs = model_kwargs_for("opcode_histogram", "phishing1")
clf = Classifier.create("opcode_histogram", **kwargs)
transforms = get_all_transforms(active=Config.active_transforms())
agent = create_agent("mab", transforms=transforms, classifier=clf)

result = agent.attack_sample(bytecode_hex, clf, max_steps=30)
print(result["evasive"], result["transforms_applied"])
```

## 8. Summaries of a completed grid

Run from the repository root once `results/` holds the grid. Each script
writes to `results-summaries/` by default.

```bash
python scripts/aggregate.py                      # asr_per_seed.csv, asr_agg.csv
python scripts/aggregate_gas.py                  # gas_per_seed.csv, gas_agg.csv
python scripts/aggregate_failure_modes.py results \
    --csv results-summaries/failure_modes_agg.csv \
    --csv-per-seed results-summaries/failure_modes_per_seed.csv
python scripts/analyze_transforms.py             # transforms_{sequential,population}_*.csv, mab_dominant.csv
python scripts/stats/asr_confidence_intervals.py # asr_confidence_intervals.csv
```

Other experiments:

| Experiment | Guide |
|---|---|
| Transferability | [transferability.md](transferability.md) |
| Adversarial training | [adversarial_training.md](adversarial_training.md) |
| Transform ablation | [scripts/ablation/README.md](../scripts/ablation/README.md) |
| On-chain replay | [replay.md](replay.md) |

## 9. Layout

See [README.md](../README.md#where-things-live) for the directory map.
