# Transform ablation

Which transforms drive evasion, and how many of the 12 are needed. Two
experiments, seed 42, over the 5 tasks × 6 classifiers.

| | script | agent | runs per cell | what it measures |
|---|---|---|---|---|
| **k-curve** | `abl_cell.sh` (one stream) / `abl_curve.sh` (all cells) | `mab` | 12 | ASR and queries as the catalogue grows k = 1..12 (nested prefixes) |
| **single transform / leave-one-out** | `abl_aoi.sh` | `random` | 24 | per-transform efficacy (alone) and marginal contribution (all but one) |

The k-curve uses MAB, the adaptive attacker. The single-transform sweep uses
`random` on purpose: random does not adapt, so single-transform ASR measures the
transform alone, not how fast Thompson sampling finds it.

The k-curve's nested prefixes follow this fixed order:

```
LIVE_NOPS, BYTE_MIMICRY, ADD_REWRITE, OPCODE_MIMICRY,
PUSH_POP_PADDING, FAKE_BRANCH, JUMPDEST_SCATTER, PUSH_EXTEND,
JUMP_SPLIT, SENSITIVE_DILUTION, SELECTOR_SPLIT, SENSITIVE_GUARD
```

## Running

Run from the repository root. Set `PY` to a Python with the requirements and the
native EVM installed (default `python3`).

```bash
# single transform + leave-one-out, one or more (dataset, classifier) cells
PY=.venv/bin/python bash scripts/ablation/abl_aoi.sh phishing1 opcode_histogram

# k-curve for one stream of cells
PY=.venv/bin/python bash scripts/ablation/abl_cell.sh rug_pull gcn_cfg ponzi gcn_cfg

# k-curve for every cell, MAXJ cells at a time
PY=.venv/bin/python MAXJ=12 bash scripts/ablation/abl_curve.sh
```

Runs are written to `results-ablation/<dataset>/<classifier>/run_*`
(`ZSC_RESULTS_DIR`), separate from the main grid in `results/`. Each finished
run appends one line to a map file:

| map | experiment | format |
|---|---|---|
| `results-summaries/ablation/curve_map.txt` | k-curve | `<dir> <ds> <clf> k=<k> mab <transforms>` |
| `results-summaries/ablation/single_map.txt` | single / leave-one-out | `<dir> <ds> <clf> <single\|loo> <transform>` |

`summary.json` does not record `--transforms`, so the map files are the only
link between a run directory and its transform set. The scripts are resumable:
an entry already in the map is skipped.

Constraints:

- **MAB must be single-worker.** Thompson sampling learns across samples, so
  never pass `--workers` with `--agent mab`. `abl_aoi.sh` runs `random`, where
  workers are safe (`WORKERS`, default 1).
- **CPU only.** `CUDA_VISIBLE_DEVICES=""` is exported in every script, as in the
  main grid.
- A single-transform run costs about 7× a multi-transform run: with one
  transform, every rejected candidate is retried with the same transform until
  the query cap.

## Tables and figures

`collect_runs.py` collects the numbers the tables and figures need from the run
directories into `results-summaries/ablation/runs.csv`. Run it after the runs above.

```bash
python scripts/ablation/collect_runs.py          # results-ablation/ -> results-summaries/ablation/runs.csv

# catalog size, leave-one-out, MAB-dominant transforms -> results-summaries/ablation/tables.tex
python scripts/ablation/build_tables.py results-summaries/ablation

# single-transform efficacy: two-panel summary and one panel per task
python scripts/figures/ablation_efficacy_transpose.py \
    --map results-summaries/ablation/single_map.txt \
    --out figures/ablation-efficacy-transpose.pdf
python scripts/figures/ablation_efficacy_pertask.py \
    --map results-summaries/ablation/single_map.txt \
    --out figures/ablation-efficacy-pertask.pdf
```

`build_tables.py` also needs two files from the main grid (seed 42 at least):
`results-summaries/asr_per_seed.csv` from `scripts/aggregate.py` (its `random_soft`
rows are the reference for leave-one-out) and `results-summaries/mab_dominant.csv`
from `scripts/analyze_transforms.py`.
