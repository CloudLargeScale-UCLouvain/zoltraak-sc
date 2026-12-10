# Transferability (RQ3)

For each (dataset, source classifier, agent, seed) cell,
`scripts/run_transferability.py` classifies every evasive bytecode produced
against the source with every other target classifier and records the fraction
labeled benign. `--agents` takes any of `random_soft`, `mab_soft`, `ga_soft`,
`ga_hard`; the default is `mab_soft ga_soft`. It reads
`results/<dataset>/<source>/run_XXX_<agent>/evasive_bytecodes.txt` and loads one
model per (classifier, dataset).

```bash
python scripts/run_transferability.py \
    --results-root results --agents mab_soft ga_soft \
    --out-per-seed results-summaries/transferability_per_seed.csv \
    --out-agg      results-summaries/transferability_agg.csv
```

`--datasets` and `--seeds` select a slice, so the work can be split across
processes and the per-seed CSVs concatenated.

Pooled summaries (`transferability_by_agent.csv`, `_by_dataset.csv`,
`_matrix_pooled.csv`, `_vs_hardness.csv`):

```bash
python scripts/analyze_transferability.py
```

The RQ1 ASR in `_vs_hardness.csv` comes from `results-summaries/asr_per_seed.csv`.

Heatmaps (two panels per dataset, MAB and GA-soft; App. F):

```bash
python scripts/plot_transferability_heatmaps.py \
    --agg results-summaries/transferability_agg.csv \
    --out-dir results-summaries/transferability_heatmaps
```

Transferability of the GA-soft runs with chromosome length 5 and 10 is in
`results-summaries/ga-length/` (see [tutorial.md](tutorial.md)).
