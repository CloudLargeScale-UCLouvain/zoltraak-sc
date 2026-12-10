# Classifiers

Six target classifiers in `classifiers/`. All share the same interface:

```python
from classifiers.factory import Classifier
from core.dataset_registry import model_kwargs_for

kwargs = model_kwargs_for("opcode_histogram", "phishing1_PhishingHook")
clf = Classifier.create("opcode_histogram", **kwargs)
is_malicious, confidence = clf.predict(bytecode_hex)
```

| Code key | Module | Description | Device |
|----------|--------|-------------|--------|
| `opcode_histogram` | `classifiers/opcode_histogram/` | Random forest on a 256-bin opcode-frequency histogram. | CPU |
| `forta_ngram` | `classifiers/forta_ngram/` | TF-IDF on opcode n-grams (1–4) + SGDClassifier. Reproduces Forta's bytecode detector. | CPU |
| `cnn_bytecode` | `classifiers/cnn_bytecode/` | MalConv-style 1D CNN on raw bytes, EIP-170 input length (24 576). | GPU |
| `eca_efficientnet` | `classifiers/eca_efficientnet/` | EfficientNet-B0 + Efficient Channel Attention on a 224 × 224 image of the bytecode. | GPU |
| `gcn_cfg` | `classifiers/cfg_gnn/` | 3-layer GCN over a ByteEye-style CFG with 20-dim per-block features. | GPU |
| `gat_cfg` | `classifiers/cfg_gnn/` | Same CFG and features as `gcn_cfg`, GATConv (4 heads on layers 1–2, 1 on layer 3). | GPU |

## Training protocol

Each classifier is trained in two phases:

1. **Stratified k-fold CV** on the training set, used only to estimate
   generalization. `k = 10` for ECA (matching the protocol of the
   original work), `k = 5` for the rest. CV mean/std are printed
   during training; HSC, Forta, CNN and ECA also persist the CV
   summary into `metrics.json`. Per-fold checkpoints are diagnostic;
   the four neural classifiers also early-stop within each fold on
   the fold's own validation partition.
2. **Final retrain** on the full training set with the same
   hyperparameters. CNN, ECA, GCN and GAT carve a 10 % held-out slice
   (seed 42) for early stopping on the validation metric; the snapshot
   with the best validation metric is saved.

`metrics.json` always reports the test-set numbers obtained by
evaluating the final model on `test_{benign,malicious}_<task>.txt`.

## Trained weights are shipped

Predict-time checkpoints (`*.joblib`, `*_final.pth`, `model.pt`) ship
under `models/<dataset>/<classifier>/`, alongside `metrics.json` and
`test_correct_malicious.txt`. The 24 adversarially trained variants (RQ4)
are not shipped; `scripts/adv_training/run_cell.sh` writes them to
`results-adv-training/models/<dataset>/<classifier>_cadv_<random|ga>/`. Per-fold CV
checkpoints (`*_fold[0-9].pth`) are not shipped — they are not used at
predict time.

## Retraining

```bash
python scripts/train_classifiers.py \
    --dataset phishing1_PhishingHook --classifier opcode_histogram

# All six on a dataset
python scripts/train_classifiers.py --dataset rug_pull --classifier all

# One classifier across all five datasets
bash scripts/train-all.sh forta_ngram
```

`metrics.json` reports clean accuracy / precision / recall / F1 / AUC.
`test_correct_malicious.txt` is the per-classifier attack pool;
`scripts/compute_intersection.py` builds the 6-way intersection over it.

## Adding a classifier

1. Create `classifiers/<name>/{model.py,train.py,features.py}`. `model.py` exposes a class extending `classifiers.base.BaseClassifier`.
2. Register it in `classifiers/factory.py::Classifier.create`.
3. Add a `train` entry point and an `output_dir_override` parameter so `scripts/train_classifiers.py` can call it.
4. Add the new key to the `--classifier` choices in `scripts/run_attack.py` and `scripts/run_attack_parallel.py`.
