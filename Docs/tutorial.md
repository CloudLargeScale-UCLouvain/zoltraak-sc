# Tutorial

End-to-end walkthrough.

## 1. Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## 2. Datasets

Five datasets under `datasets/`. Each holds `train_{benign,malicious}_<short>.txt` and `test_{benign,malicious}_<short>.txt`.

| Dataset | Directory | Malicious source | Benign source |
|---------|-----------|------------------|---------------|
| Phishing 1 | `datasets/phishing1_PhishingHook/` | PhishingHook | PhishingHook |
| Phishing 2 | `datasets/phishing2_sizematched/` | He et al. | Etherscan, matched on compiler era |
| Rug pull | `datasets/rug_pull/` | SoK rug pull dataset (Sun et al.) | Etherscan, matched on compiler era |
| Ponzi | `datasets/ponzi/` | PonziGuard | Etherscan, matched on compiler era |
| Honeypot | `datasets/honeypots_matched/` | HoneyBadger (Torres et al.) | Etherscan, matched on compiler era |

For the four tasks other than Phishing 1, the benign set is an equal-sized draw from a pool of Etherscan contracts (2015 to 2023), matched to the malicious set on compiler era (the range of solc versions, inferred from the bytecode metadata format). Sources and citations are in [README.md](../README.md#datasets).

The audit scripts behind App. G are listed in [scripts/dataset/README.md](../scripts/dataset/README.md), for example:

```bash
# Solidity metadata-format distribution (backs the table in Appendix G)
python scripts/dataset/analyze_metadata_distribution.py [--latex]

# Bytecode size distribution, malicious vs corresponding benign
python scripts/dataset/analyze_size_distribution.py [--latex]
```

A third script reports duplicates and cross-task overlaps:

```bash
python scripts/dataset/check_duplicates.py
```

Section (C2) of its output reports cross-task malicious overlap. The
upstream sources are not disjoint: in particular, the Honeypot
(HoneyBadger) and Rug pull (SoK) malicious sets share 245 contracts at
source, and those duplicates are preserved in both task splits with the
same `malicious=1` label. Per-task ASR/AMR numbers are unaffected
because each task is evaluated on its own test split independently;
the duplicates are kept to preserve the published task definitions.

## 3. Train classifiers (optional — predict-time weights are shipped)

Trained weights ship under `models/<dataset>/<classifier>/`, so this
step is only needed when you want to retrain from scratch or extend
the framework. Skip ahead to step 4 if the shipped weights are enough.

```bash
# All six classifiers on one dataset
python scripts/train_classifiers.py --dataset phishing1_PhishingHook --classifier all

# A single classifier
python scripts/train_classifiers.py --dataset ponzi --classifier opcode_histogram

# One classifier across all five datasets
bash scripts/train-all.sh forta_ngram
```

Outputs save to `models/<dataset>/<classifier>/`: weights (`*.joblib`,
`*_final.pth`, `model.pt`), per-fold checkpoints, `metrics.json`,
and `test_correct_malicious.txt`.

## 4. Build the attack pool

Run steps 4 and 5 on CPU, as for the paper: on a GPU a few borderline predictions
flip. `build_sample_mapping.py` and the grid scripts set `CUDA_VISIBLE_DEVICES=""`
themselves; export it yourself before calling the attack runners directly.

Per-classifier pool of correctly classified malicious test samples:

```bash
python scripts/build_sample_mapping.py --dataset phishing1_PhishingHook
```

Six-classifier intersection (the paper's shared attack set):

```bash
python scripts/compute_intersection.py --dataset phishing1_PhishingHook
```

## 5. Run an attack

The paper's runs use `run_attack_parallel.py`. It attacks the shared attack set
(`models/<dataset>/test_common_correct_malicious.txt`) and seeds sample `i` with
`seed + i`, so the result does not depend on `--workers`:

```bash
python scripts/run_attack_parallel.py \
    --dataset phishing1_PhishingHook \
    --classifier opcode_histogram \
    --agent ga --workers 14 --seed 42
```

For `mab`, leave out `--workers`: it then runs with one worker, as it must,
because it learns across samples.

`scripts/run_attack.py` is a single-process runner for debugging. It attacks the
classifier's own pool (`models/<dataset>/<classifier>/test_correct_malicious.txt`)
with one seed for the whole run, so its numbers differ from the paper's:

```bash
python scripts/run_attack.py \
    --dataset phishing1_PhishingHook \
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

kwargs = model_kwargs_for("opcode_histogram", "phishing1_PhishingHook")
clf = Classifier.create("opcode_histogram", **kwargs)
transforms = get_all_transforms(active=Config.active_transforms())
agent = create_agent("mab", transforms=transforms, classifier=clf)

result = agent.attack_sample(bytecode_hex, clf, max_steps=30)
print(result["evasive"], result["transforms_applied"])
```

## 8. Paper numbers from a completed grid

Run from the repository root once `results/` holds the full grid. Each script
writes to `results-summaries/` by default.

```bash
python scripts/aggregate.py                      # asr_per_seed.csv, asr_agg.csv
python scripts/aggregate_gas.py                  # gas_per_seed.csv, gas_agg.csv
python scripts/aggregate_failure_modes.py results \
    --csv results-summaries/failure_modes_agg.csv \
    --csv-per-seed results-summaries/failure_modes_per_seed.csv
python scripts/analyze_transforms.py             # transforms_{sequential,population}_*.csv, mab_dominant.csv
python scripts/stats/asr_confidence_intervals.py # asr_confidence_intervals.csv
python scripts/render_paper_tables.py            # RQ1/RQ2 tables (LaTeX) from asr_agg.csv
python scripts/render_paper_tables.py --only classifier-perf   # from models/*/metrics.json
python scripts/render_paper_tables.py --only failure-modes
```

Other experiments:

| Experiment | Guide |
|---|---|
| Transferability (RQ3) | [transferability.md](transferability.md) |
| Adversarial training (RQ4) | [adversarial_training.md](adversarial_training.md) |
| Bytecode normalizer (RQ4) | `scripts/normalizer_eval.py --help`; tables: `python scripts/normalizer_tables.py` (from `results-summaries/normalizer/`) |
| Transform ablation | [scripts/ablation/README.md](../scripts/ablation/README.md) |
| GA chromosome length 5 and 10 (App. D) | `scripts/ga_length/` (below) |
| EVeilM baseline (App. I) | [eveilm_baseline.md](eveilm_baseline.md) |
| On-chain replay (App. J) | [replay.md](replay.md) |
| Code-reading opcodes (`tab:introspective`) | `python scripts/count_introspective.py` |

GA chromosome length:

```bash
T=5  bash scripts/ga_length/run_grid.sh <workers> "phishing1_PhishingHook opcode_histogram" ...   # every (dataset, classifier)
T=10 bash scripts/ga_length/run_grid.sh <workers> "phishing1_PhishingHook opcode_histogram" ...
bash scripts/ga_length/run_transferability.sh
python scripts/ga_length/build_asr_cost_table.py   # -> results-summaries/ga-length/ga_length_asr_cost.csv
python scripts/ga_length/build_transfer_table.py   # -> results-summaries/ga-length/transferability_*.csv
```

## 9. Layout

See [README.md](../README.md#where-things-live) for the directory map.
