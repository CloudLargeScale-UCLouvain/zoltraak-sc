# zoltraak-sc

Opaque-box adversarial attacks on ML-based malicious smart contract detectors.
The attacks rewrite EVM runtime bytecode with twelve semantics-preserving
transforms and search for a combination that the target classifier labels
benign. Three optimizers are included (`random`, `mab`, `ga`); GA runs with
soft-label (score) or hard-label (decision only) feedback.

The repository also contains six target classifiers, five detection tasks,
adversarial training, transferability, a transform ablation, and an on-chain
replay tool that checks that rewritten contracts behave like the originals.

To reproduce the paper's results, use the [`paper`](https://github.com/CloudLargeScale-UCLouvain/zoltraak-sc/tree/paper) branch.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python scripts/build_sample_mapping.py \
    --dataset rug_pull --classifiers opcode_histogram
python scripts/run_attack.py \
    --dataset rug_pull --classifier opcode_histogram \
    --agent random --sample-limit 200 --max-steps 10 --seed 42
```

This uses the shipped classifier and attacks 200 samples. The run summary is
written to `results/rug_pull/opcode_histogram/run_*/summary.json`.

`run_attack.py` is a single-process runner for trying things out: it attacks the
classifier's own pool of correctly classified samples with one seed per run.
`run_attack_parallel.py` attacks the set of samples that all six classifiers
detect, seeding sample `i` with `base_seed + i`, so results do not depend on the
number of workers (see [Docs/tutorial.md](Docs/tutorial.md)).

Run attacks on CPU (`export CUDA_VISIBLE_DEVICES=""`): on a GPU, a few
borderline predictions of the neural classifiers can flip.

## Where things live

| Path | Contents |
|------|----------|
| `agents/`, `transforms/`, `classifiers/`, `core/`, `evm/` | Framework code. `native/`: optional Rust build of the built-in EVM. |
| `conf/config.ini` | Active transforms. |
| `scripts/` | Training, attacks, aggregation, transferability, adversarial training, ablation, figures. |
| `scripts/replay/`, `gas-gadget/` | On-chain replay (behavior preservation and gas). |
| `datasets/` | Per-task train/test splits, the benign byte profile, bytecode-to-address mappings for the replay. |
| `models/<dataset>/<classifier>/` | Trained classifiers and their `metrics.json`. |

Run outputs are written to `results/` (or `$ZSC_RESULTS_DIR`). Several analysis
and figure scripts read files produced by earlier steps (for example aggregated
CSVs in `results-summaries/`); each script's docstring or README says which
files it needs and which script generates them.

## Datasets

Five detection tasks, each a set of malicious contracts paired with benign
contracts, with stratified 80/20 train/test splits. The malicious contracts
come from the sources below; please cite them if you use the data.

| Folder | Task | Malicious source | Benign source |
|--------|------|------------------|---------------|
| `phishing1/` | Phishing 1 | PhishingHook [1] | PhishingHook [1] |
| `phishing2/` | Phishing 2 | He et al. [2] | Etherscan |
| `rug_pull/` | Rug pull | Sun et al. [3] | Etherscan |
| `ponzi/` | Ponzi | PonziGuard [4] | Etherscan |
| `honeypots/` | Honeypot | HoneyBadger [5] | Etherscan |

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

## Documentation

- [tutorial.md](Docs/tutorial.md): end-to-end walkthrough
- [threat_model.md](Docs/threat_model.md): problem statement
- [attack_pipeline.md](Docs/attack_pipeline.md): how one attack runs, the built-in EVM and its Rust backend, the proof-checked jump fixup
- [agents.md](Docs/agents.md): the optimizers and their settings
- [transforms_guide.md](Docs/transforms_guide.md): the twelve transforms
- [classifiers_guide.md](Docs/classifiers_guide.md): the six classifiers, and how to add one
- [transferability.md](Docs/transferability.md): transferability between classifiers
- [adversarial_training.md](Docs/adversarial_training.md): adversarial training
- [replay.md](Docs/replay.md): on-chain replay
- [scripts/ablation/README.md](scripts/ablation/README.md): transform ablation

## License

The code is released under the Apache License 2.0 (see [LICENSE](LICENSE)). The
datasets come from the sources cited above; refer to them for their terms of use.
