# Case study: LookAhead (§5)

Attacks LookAhead's hybrid detector (Gigahorse features + XGBoost, transformer on the decompiled
text, KNN meta classifier) with the same optimizers and transforms as the main grid.
LookAhead's code and data are used as released; only the scripts below are ours.

| File | Role |
|------|------|
| `train_save.py` | trains LookAhead's model as its `evaluate_all.py` does, for one time split, and saves it with its test-set scores |
| `build_attacks.py` | exports the stored features row, bytecode and block of each LookAhead attack contract |
| `prep_samples.py` | targets = test attack contracts the model flags whose re-extracted features reproduce the stored score |
| `la_lookahead.py` | LookAhead as a classifier: one query = Gigahorse features + decompiled text of the candidate, then the saved model |
| `la_attack.py` | one (optimizer, contract) attack, proof-checked jump fixup on; `--zero-public-check` adds the rule |
| `aggregate.py` | ASR per optimizer of one output directory |
| `rule_fpr.py` | false positives on the benign test contracts, without and with the rule |

## Setup

- A LookAhead checkout (`LA_ROOT`) with its dataset and Gigahorse built in `decompiler/`. Python 3.12
  (LookAhead's transformer code needs it), with LookAhead's requirements and this repository's.
- `codetext.py` reads `ALCHEMY_APIKEY` (Ethereum archive RPC). For BNB Smart Chain contracts,
  `la_lookahead.py` calls `decompiler/codetext_bsc.py`: a copy of `codetext.py` with two lines
  changed, the storage-target lookup passing `"bsc"` instead of `"eth"` and the BSC provider pointing
  at a BNB archive endpoint. The released script passes `"eth"` for every contract.
- `LA_GH_PYTHON`: the Python that runs `codetext.py` (default `python3`).

## Running (seed 42, 30 steps)

```bash
export LA_ROOT=/path/to/LookAhead ALCHEMY_APIKEY=...
(cd $LA_ROOT/model_eval && python /path/to/repo/lookahead/train_save.py 0 /path/to/model)   # seed 0, last split; a third argument 0, 1 or 2 selects an earlier split
python lookahead/build_attacks.py $LA_ROOT attacks.json
python lookahead/prep_samples.py /path/to/model attacks.json samples.json 8
# for each optimizer in random mab ga and each usable address in samples.json:
python lookahead/la_attack.py <optimizer> /path/to/model samples.json <address> out 42 30 [--zero-public-check]
python lookahead/aggregate.py out
python lookahead/rule_fpr.py $LA_ROOT /path/to/model
```

A query whose feature extraction fails or takes longer than the 70 s timeout of LookAhead's client
counts as detected.
