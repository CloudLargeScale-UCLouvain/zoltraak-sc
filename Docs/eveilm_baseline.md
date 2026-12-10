# EVeilM baseline (App. I)

We compare against **EVeilM**, an EVM bytecode obfuscator by Titouan Forissier
(KTH, 2024), as used by De Rosa et al., *"Seeing Through EVM Bytecode
Obfuscation"*. EVeilM applies a fixed technique set once, with no classifier
feedback, so each of its 15 configurations costs one query per contract. De Rosa
et al. released obfuscated corpora for our Phishing 1 and Honeypot contracts; on
Phishing 2, Rug pull and Ponzi we run the repaired generator on our attack sets in
the same way.

Results: `results-summaries/baseline/baseline_eveilm_fixed.csv` (repaired corpus, the five tasks;
`tab:baseline-eveilm`, `tab:baseline-eveilm-appendix` use the `eveilm_union` rows, column
`asr_constrained`) and `results-summaries/baseline/baseline_eveilm.csv` (released corpus, Phishing 1 and Honeypot).

## Two corpora

| Corpus | Directory | What it is |
|--------|-----------|-----------|
| as-released | `data/baselines/eveilm/<dataset>/` | the released corpus, evaluated unchanged |
| repaired | `data/baselines/eveilm_fixed/<dataset>/` | the same generator with the address-fixup step restored |

The as-released corpus is dominated by bytecode whose jump operands no longer
point at valid `JUMPDEST`s, so most of it fails to deploy: the batch script that
produced it never calls `Contract.link_jumpdest_push()`. The repaired run
restores that call. **We report the repaired corpus as the baseline**: the
as-released numbers measure broken bytecode, not the tool.

## Reproducing

```bash
# 1. Extract the released corpus from the published archive.
python scripts/extract_eveilm_baseline.py --archive /path/to/obfuscation_sc_v3.zip

# 2. Regenerate with the address fixup restored (needs a checkout of EVeilM, --eveilm),
#    then package the output for the evaluator.
python scripts/generate_eveilm_corrected.py --contracts <attack-set file> \
    --out-dir data/baselines/eveilm_fixed/<dataset> --eveilm /path/to/EVeilM
python scripts/package_eveilm_corpus.py --src data/baselines/eveilm_fixed/<dataset> --dataset <dataset>

# 3. Evaluate a corpus against the six classifiers, one process per (dataset, classifier).
bash scripts/run_baseline_grid.sh                               # repaired corpus
ROOT=data/baselines/eveilm bash scripts/run_baseline_grid.sh    # as-released corpus
```

`run_baseline_eveilm.py --help` lists the options for a single cell.
`generate_eveilm_corrected.py --no-fix` reproduces the released artifact with
the repair off, which checks that the generator matches it before the repaired
run is used. A configuration that raises writes `<<FAILED>>`, distinct from the
released corpus's own `<<PLACEHOLDER>>` for missing outputs; both count as attack
failures.

Reported per configuration: `asr_raw` (share of the attack set the classifier
labels benign, missing outputs counted as failures) and `asr_constrained` (the
same, but the variant must also be valid hex, within EIP-170, and have every
statically resolvable `PUSH`+`JUMP/JUMPI` target on a `JUMPDEST`).

## Attribution

The defects are in the fork used to produce the released corpora, not in the
original EVeilM. The corpora are described as released; the generating harness
was not published, so no claim is made about how it was invoked.
