# zoltraak-sc

Opaque-box, problem-space adversarial attacks on ML-based malicious
smart contract detectors. Six classifiers × five datasets × twelve
semantics-preserving EVM bytecode transforms. Three optimizer algorithms
(`random`, `mab`, `ga`); GA runs under both soft- and hard-label feedback,
giving four settings per (dataset, classifier).

This branch holds the code, data and result summaries behind the paper
*Zoltraak-sc: Adversarial Robustness of ML-Based Detection of Malicious Smart
Contracts*, and reproduces its numbers. To use the tool on your own classifiers
or data, use the `main` branch.

- **Run one attack** in 5 minutes: see [Quick start](#quick-start).
- **Read the code:** start at [Docs/tutorial.md](Docs/tutorial.md).

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python scripts/build_sample_mapping.py \
    --dataset phishing1_PhishingHook --classifiers opcode_histogram
python scripts/run_attack.py \
    --dataset phishing1_PhishingHook --classifier opcode_histogram \
    --agent random --sample-limit 200 --max-steps 10 --seed 42
```

Uses the shipped classifier and attacks 200 samples; about 3 minutes on a CPU
laptop. The per-run summary lands at `results/phishing1_PhishingHook/opcode_histogram/run_*/summary.json`.
`run_attack.py` is a single-process runner for trying things out: it attacks the
classifier's own pool of correctly classified samples with one seed per run. The
paper's numbers come from `run_attack_parallel.py`, which attacks the shared
attack set with seed `base_seed + i` for sample `i` (see [Docs/tutorial.md](Docs/tutorial.md)).

> **Heads-up.** This smoke test is intentionally undersized
> (`--sample-limit 200 --max-steps 10`). If you run the aggregators
> (`scripts/aggregate.py`, `aggregate_gas.py`, `aggregate_failure_modes.py`,
> `analyze_transforms.py`) on a tree that contains it, it is mixed into the
> per-cell averages; the aggregators print
> `[warn] n_samples=200 (expected 552)` to make this visible.

## Where things live

| Path | Contents |
|------|----------|
| `agents/`, `transforms/`, `classifiers/`, `core/`, `evm/` | Framework code. `native/`: optional Rust build of the built-in EVM. |
| `conf/config.ini` | Active transforms. |
| `scripts/` | Training, attack, aggregation and paper-table scripts. |
| `scripts/adv_training/`, `scripts/ablation/`, `scripts/ga_length/` | RQ4 pipeline, transform ablation, GA chromosome-length runs. |
| `scripts/dataset/` | Dataset audits (App. G). |
| `scripts/replay/` | Replay input mapping and the App. J aggregation. |
| `gas-gadget/` | On-chain replay tool (behavior preservation and gas). |
| `datasets/` | Per-task train/test splits, the benign byte profile, bytecode → address mappings for the replay. |
| `recompile/`, `lookahead/` | Recompilation baseline (RQ1) and LookAhead case study. |
| `models/<dataset>/<clf>/` | Trained predict-time checkpoints + `metrics.json`. Per-fold CV checkpoints are not shipped (regenerate by retraining). |
| `results-summaries/` | Aggregated CSVs and rendered tables behind the paper: RQ1–RQ3 at the top level, `adv-training/` and `normalizer/` (RQ4), `replay/` (on-chain replay), `baseline/` (EVeilM), `recompile/` (recompilation baseline), `ablation/`, `ga-length/`. |

Run outputs are not shipped and are written by the scripts to `results/` (main
grid: 5 datasets × 6 classifiers × 4 settings × seeds 42–44),
`results-adv-training/`, `results-ablation/` and `results-ga-length/`. The EVeilM
baseline corpora go to `data/baselines/`.

## Datasets

Five detection tasks, each a set of malicious contracts paired with benign
contracts, with stratified 80/20 train/test splits. The malicious contracts
come from the sources below; please cite them if you use the data.

| Folder | Task | Malicious source | Benign source |
|--------|------|------------------|---------------|
| `phishing1_PhishingHook/` | Phishing 1 | PhishingHook [1] | PhishingHook [1] |
| `phishing2_sizematched/` | Phishing 2 | He et al. [2] | Etherscan |
| `rug_pull/` | Rug pull | Sun et al. [3] | Etherscan |
| `ponzi/` | Ponzi | PonziGuard [4] | Etherscan |
| `honeypots_matched/` | Honeypot | HoneyBadger [5] | Etherscan |

"Etherscan" is a pool of 22,109 contracts (2015 to 2023) that we collected from
Etherscan. For each of these four tasks, we draw an equal-sized benign set from it,
matched to the malicious set on compiler era (the range of solc versions, inferred
from the bytecode metadata format).
For Phishing 1, we removed the 31 bytecodes that appear in both the benign and
malicious sets of PhishingHook.

The `replay_mapping/` folders map each bytecode to an Ethereum address. The
addresses come from the sources above; we matched them to the bytecodes with
`eth_getCode`.

[1] P. De Rosa, S. Queyrut, Y.-D. Bromberg, P. Felber, V. Schiavoni.
PhishingHook: Catching Phishing Ethereum Smart Contracts Leveraging EVM Opcodes.
DSN 2025. Data: https://doi.org/10.5281/zenodo.15076626

[2] B. He, X. Hu, Y. Hu, T. Yu, R. Chang, L. Wu, Y. Zhou. Phishing Tactics Are
Evolving: An Empirical Study of Phishing Contracts on Ethereum. Proc. ACM Meas.
Anal. Comput. Syst. 9(2), 2025.

[3] D. Sun, W. Ma, L. Nie, Y. Liu. SoK: A Taxonomic Analysis of DeFi Rug Pulls:
Types, Dataset, and Tool Assessment. Proc. ACM Softw. Eng. 2(ISSTA), 2025.
Data: https://github.com/dianxiang-sun/rug_pull_dataset

[4] R. Liang, J. Chen, K. He, Y. Wu, G. Deng, R. Du, C. Wu. PonziGuard:
Detecting Ponzi Schemes on Ethereum with Contract Runtime Behavior Graph (CRBG).
ICSE 2024.

[5] C. F. Torres, M. Steichen, R. State. The Art of the Scam: Demystifying
Honeypots in Ethereum Smart Contracts. USENIX Security 2019.

## Code per research question

| Paper | Code | Shipped results |
|-------|------|-----------------|
| §5 Datasets, attack set (`tab:datasets`); App. G audits | `scripts/build_sample_mapping.py`, `scripts/compute_intersection.py`, `scripts/dataset/` | `models/<dataset>/test_common_correct_malicious.txt` |
| §5 Classifier performance (`tab:classifier-perf`); App. B (`tab:clf-precrec`) | `scripts/train_classifiers.py`, `render_paper_tables.py --only classifier-perf` | `models/*/*/metrics.json`, `paper_tables/classifier-perf.tex` |
| RQ1 ASR (`tab:evasion`), bootstrap intervals | `scripts/run_attack_parallel.py` via `scripts/attack-resume.sh`, `scripts/aggregate.py`, `scripts/stats/asr_confidence_intervals.py`, `render_paper_tables.py --only evasion` | `asr_*.csv`, `asr_confidence_intervals.csv`, `paper_tables/evasion.tex` |
| RQ1 recompilation baseline | `recompile/` ([README](recompile/README.md)) | `recompile/summary.csv` |
| RQ1 comparison with EVeilM (`tab:baseline-eveilm`); App. I | [Docs/eveilm_baseline.md](Docs/eveilm_baseline.md) | `baseline/` |
| RQ2 queries and bytes added (`tab:cost`); App. D (`tab:cost-per-task`, `tab:bloat-per-task`) | `render_paper_tables.py --only cost`, `bloat`, `cost-per-task`, `bloat-per-task`; `scripts/aggregate_gas.py` | `asr_agg.csv`, `gas_*.csv`, `paper_tables/` |
| RQ2 GA sequence length; App. D (`tab:ga-length`) | `scripts/ga_length/` | `ga-length/` |
| RQ2 behavior on past transactions (`tab:gas-cost`); App. J (`tab:equivalence-grid`, `tab:attack-cost`, `tab:introspective`) | `gas-gadget/`, `scripts/replay/`, `scripts/count_introspective.py` ([Docs/replay.md](Docs/replay.md)) | `replay/` |
| RQ3 transform ablation (`fig:ablation`); App. D (`tab:loo`, `tab:catalog-size`, `fig:ablation-pertask`) | `scripts/ablation/`, `scripts/figures/` ([README](scripts/ablation/README.md)) | `ablation/` |
| RQ3 transform selection; App. D (`tab:mab-dominant`) | `scripts/analyze_transforms.py`, `scripts/ablation/build_tables.py` | `mab_dominant.csv`, `transforms_*.csv` |
| RQ3 attack failures; App. E | `scripts/aggregate_failure_modes.py`, `render_paper_tables.py --only failure-modes` | `failure_modes_*.csv`, `paper_tables/failure-modes.tex` |
| RQ3 transferability (`fig:transfer-*`); App. F (`tab:transfer-hardness`) | `scripts/run_transferability.py`, `scripts/analyze_transferability.py`, `scripts/plot_transferability_heatmaps.py` ([Docs/transferability.md](Docs/transferability.md)) | `transferability_*.csv`, `transferability_heatmaps/` |
| RQ4 adversarial training (`tab:def-amr`, `tab:def-fpr`); App. H (`tab:adv-*`) | `scripts/adv_training/`, `scripts/adv_*.py`, `render_paper_tables.py --only adv-*` ([Docs/adversarial_training.md](Docs/adversarial_training.md)) | `adv-training/` |
| RQ4 normalizing the bytecode (`tab:def-amr`, `tab:def-fpr`); App. H (`tab:normalizer`) | `evm/normalizer.py`, `scripts/normalizer_eval.py`, `scripts/normalizer_tables.py` | `normalizer/` |
| §5 Case study: the LookAhead pipeline | `lookahead/` ([README](lookahead/README.md)) | – |

Paths in the last column are under `results-summaries/` unless they start with `models/`.

## Documentation

- [tutorial.md](Docs/tutorial.md): end-to-end walkthrough, and how to regenerate each table
- [threat_model.md](Docs/threat_model.md): problem statement
- [attack_pipeline.md](Docs/attack_pipeline.md): how one attack runs, the built-in EVM and its Rust backend, the proof-checked jump fixup
- [agents.md](Docs/agents.md): the optimizers and their settings
- [transforms_guide.md](Docs/transforms_guide.md): the twelve transforms
- [classifiers_guide.md](Docs/classifiers_guide.md): the six target classifiers
- [transferability.md](Docs/transferability.md): RQ3
- [adversarial_training.md](Docs/adversarial_training.md): RQ4
- [replay.md](Docs/replay.md): on-chain replay
- [eveilm_baseline.md](Docs/eveilm_baseline.md): comparison with the EVeilM obfuscator
- [scripts/ablation/README.md](scripts/ablation/README.md): transform ablation

## License

The code is released under the Apache License 2.0 (see [LICENSE](LICENSE)). The
datasets come from the sources cited above; refer to them for their terms of use.
