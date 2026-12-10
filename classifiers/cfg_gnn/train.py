"""
Train the CFG-GNN classifier (GCN or GAT variant).

Run through scripts/train_classifiers.py, which passes the dataset's
train/test files and writes the model to models/<dataset>/<classifier>/.
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from classifiers.cfg_gnn.cfg_builder import build_cfg
from classifiers.cfg_gnn.features import cfg_to_feature_matrix, NUM_FEATURES
from classifiers.cfg_gnn.gnn import create_model
from core.config import PROJECT_ROOT


def set_seed(seed: int = 42):
    """Seed all RNGs so weight init and batch order are reproducible run-to-run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_bytecodes(path: str):
    """Load bytecodes from a text file (one per line)."""
    lines = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)
    return lines


def _bytecode_to_data(bytecode_hex: str, label: int) -> Data:
    """Convert a single bytecode to a PyG Data object with label."""
    cfg = build_cfg(bytecode_hex)
    x = cfg_to_feature_matrix(cfg.blocks)
    x = torch.from_numpy(x)

    if cfg.edges:
        src, dst = zip(*cfg.edges)
        edge_index = torch.tensor([list(src), list(dst)], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=torch.tensor([label], dtype=torch.float32))


def _build_dataset(bytecodes, labels, desc=""):
    """Convert bytecodes + labels to list of PyG Data objects."""
    dataset = []
    failed = 0
    for i, (bc, lbl) in enumerate(zip(bytecodes, labels)):
        if (i + 1) % 500 == 0:
            print(f"  {desc}: {i+1}/{len(bytecodes)} processed...")
        try:
            data = _bytecode_to_data(bc, lbl)
            dataset.append(data)
        except Exception:
            failed += 1
    if failed > 0:
        print(f"  {desc}: {failed}/{len(bytecodes)} samples failed CFG extraction")
    return dataset


def _compute_normalization(dataset):
    """Compute per-feature mean and std across all nodes in the dataset."""
    all_features = []
    for data in dataset:
        all_features.append(data.x.numpy())
    all_features = np.concatenate(all_features, axis=0)
    mean = all_features.mean(axis=0).astype(np.float32)
    std = all_features.std(axis=0).astype(np.float32)
    return mean, std


def _normalize_dataset(dataset, mean, std):
    """Normalize features in-place."""
    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std) + 1e-8
    for data in dataset:
        data.x = (data.x - mean_t) / std_t


def _normalized_copy(dataset, mean, std):
    """Return cloned Data objects with normalized features (originals untouched)."""
    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std) + 1e-8
    out = []
    for data in dataset:
        d = data.clone()
        d.x = (d.x - mean_t) / std_t
        out.append(d)
    return out


def train(model_type: str = "gcn", train_malicious_override=None, output_dir_override=None,
          dataset_paths=None):
    """Train CFG-GNN classifier.

    Args:
        model_type: "gcn" or "gat".
        train_malicious_override: Custom malicious training file (for adversarial training).
        output_dir_override: Custom output directory (to avoid overwriting C₀ models).
        dataset_paths: Dict with keys train_benign, train_malicious, test_benign, test_malicious.
                       When provided, overrides all default paths.
    """
    model_name = f"{model_type.upper()}-CFG"
    set_seed(42)
    print(f"=== {model_name} Training ===\n")

    # Hyperparameters
    hidden_dim = 64
    dropout = 0.3
    lr = 1e-3
    weight_decay = 1e-4
    epochs = 80
    batch_size = 64
    patience = 15

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model type: {model_type}")

    # --- Load data ---
    if dataset_paths:
        train_benign_path = dataset_paths["train_benign"]
        train_malicious_path = train_malicious_override or dataset_paths["train_malicious"]
        test_benign_path = dataset_paths["test_benign"]
        test_malicious_path = dataset_paths["test_malicious"]
    else:
        raise ValueError("dataset_paths is required (use scripts/train_classifiers.py)")

    print("Loading bytecodes...")
    train_benign = _load_bytecodes(train_benign_path)
    train_malicious = _load_bytecodes(train_malicious_path)
    test_benign = _load_bytecodes(test_benign_path)
    test_malicious = _load_bytecodes(test_malicious_path)

    print(f"  Train: {len(train_benign)} benign + {len(train_malicious)} malicious")
    print(f"  Test:  {len(test_benign)} benign + {len(test_malicious)} malicious")

    # --- Build graph datasets ---
    print("\nBuilding CFGs and extracting features...")
    t0 = time.time()

    train_data = (_build_dataset(train_benign, [0] * len(train_benign), "train_benign") +
                  _build_dataset(train_malicious, [1] * len(train_malicious), "train_malicious"))
    test_data = (_build_dataset(test_benign, [0] * len(test_benign), "test_benign") +
                 _build_dataset(test_malicious, [1] * len(test_malicious), "test_malicious"))

    print(f"  CFG extraction: {time.time() - t0:.1f}s")
    print(f"  Train graphs: {len(train_data)}, Test graphs: {len(test_data)}")

    # Feature normalization is fit *inside* each CV fold (below) and, for the
    # final model, on the full training set only (never on test). train_data /
    # test_data are kept raw here so CV folds can normalize from fold-train alone.

    def _train_one(train_subset, val_subset, label):
        """Train one (train/val) split with early stopping; return best_state, best_val_acc."""
        train_loader_ = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader_ = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
        model_ = create_model(model_type, in_dim=NUM_FEATURES, hidden_dim=hidden_dim,
                              dropout=dropout).to(device)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=lr, weight_decay=weight_decay)
        criterion_ = nn.BCEWithLogitsLoss()

        best_val_loss_ = float("inf")
        best_state_ = None
        best_val_acc_ = 0.0
        epochs_no_improve_ = 0

        for epoch in range(1, epochs + 1):
            model_.train()
            for batch in train_loader_:
                batch = batch.to(device)
                optimizer_.zero_grad()
                logits = model_(batch.x, batch.edge_index, batch.batch).squeeze(-1)
                loss = criterion_(logits, batch.y)
                loss.backward()
                optimizer_.step()

            model_.eval()
            v_loss, v_correct, v_total = 0.0, 0, 0
            with torch.no_grad():
                for batch in val_loader_:
                    batch = batch.to(device)
                    logits = model_(batch.x, batch.edge_index, batch.batch).squeeze(-1)
                    loss = criterion_(logits, batch.y)
                    v_loss += loss.item() * batch.y.size(0)
                    preds = (torch.sigmoid(logits) >= 0.5).float()
                    v_correct += (preds == batch.y).sum().item()
                    v_total += batch.y.size(0)
            v_loss /= v_total
            v_acc = v_correct / v_total

            if epoch % 5 == 0 or epoch == 1:
                print(f"  [{label}] Epoch {epoch:3d}: val_loss={v_loss:.4f} val_acc={v_acc:.4f}")

            if v_loss < best_val_loss_:
                best_val_loss_ = v_loss
                best_val_acc_ = v_acc
                best_state_ = {k: v.cpu().clone() for k, v in model_.state_dict().items()}
                epochs_no_improve_ = 0
            else:
                epochs_no_improve_ += 1
                if epochs_no_improve_ >= patience:
                    print(f"  [{label}] Early stopping at epoch {epoch}")
                    break

        return best_state_, best_val_acc_

    # --- 5-fold cross-validation (performance estimation only) ---
    train_labels = np.array([int(d.y.item()) for d in train_data])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs = []
    print(f"\n--- 5-Fold Cross-Validation ---")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(train_data)), train_labels)):
        print(f"\n--- Fold {fold+1}/5 ---")
        fold_train_raw = [train_data[i] for i in tr_idx]
        fold_val_raw = [train_data[i] for i in va_idx]
        # Fit normalization on fold-train only, then apply to both (no val leakage).
        fold_mean, fold_std = _compute_normalization(fold_train_raw)
        fold_train = _normalized_copy(fold_train_raw, fold_mean, fold_std)
        fold_val = _normalized_copy(fold_val_raw, fold_mean, fold_std)
        _, fold_acc = _train_one(fold_train, fold_val, f"fold{fold+1}")
        fold_accs.append(fold_acc)
        print(f"  Fold {fold+1} best val_acc: {fold_acc:.4f}")
    print(f"\nMean CV accuracy: {np.mean(fold_accs):.4f} (+/- {np.std(fold_accs):.4f})")

    # --- Normalize for the final model: fit on full train only, apply to test ---
    feat_mean, feat_std = _compute_normalization(train_data)
    _normalize_dataset(train_data, feat_mean, feat_std)
    _normalize_dataset(test_data, feat_mean, feat_std)

    # --- Final model: retrain on full training set with 10% held-out for early stopping ---
    print("\n--- Final Model: Retrain on Full Training Set ---")
    n_val = max(1, int(len(train_data) * 0.1))
    n_train = len(train_data) - n_val
    rng = torch.Generator().manual_seed(42)
    train_subset, val_subset = torch.utils.data.random_split(
        train_data, [n_train, n_val], generator=rng
    )
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    best_state, final_val_acc = _train_one(train_subset, val_subset, "final")
    print(f"  Final model val_acc: {final_val_acc:.4f}")

    model = create_model(model_type, in_dim=NUM_FEATURES, hidden_dim=hidden_dim,
                         dropout=dropout).to(device)
    model.load_state_dict(best_state)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {model.__class__.__name__}, {param_count} trainable parameters")

    # --- Final evaluation ---
    print("\n--- Test Set Evaluation ---")
    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch).squeeze(-1)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_proba = np.array(all_probs)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    cm = confusion_matrix(y_true, y_pred)

    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
    print(f"    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")
    print(f"\n{classification_report(y_true, y_pred, target_names=['benign', 'malicious'])}")

    correct_mal = int(sum((y_pred == 1) & (y_true == 1)))
    total_mal = int(sum(y_true == 1))
    print(f"  Correctly classified malicious: {correct_mal}/{total_mal}")

    # --- Save model ---
    classifier_name = f"{model_type}_cfg"
    output_dir = Path(output_dir_override) if output_dir_override else PROJECT_ROOT / "models" / classifier_name
    output_dir.mkdir(parents=True, exist_ok=True)

    model_filename = "model.pt"
    model_path = output_dir / model_filename
    checkpoint = {
        "model_state_dict": best_state,
        "model_type": model_type,
        "in_dim": NUM_FEATURES,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "feat_mean": feat_mean.tolist(),
        "feat_std": feat_std.tolist(),
    }
    torch.save(checkpoint, model_path)
    print(f"\n  Model saved to: {model_path}")

    # Save metrics
    metrics = {
        "model_type": model_type,
        "test_accuracy": round(accuracy, 4),
        "test_precision": round(precision, 4),
        "test_recall": round(recall, 4),
        "test_f1": round(f1, 4),
        "test_auc_roc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
        "n_train": len(train_data),
        "n_test": len(test_data),
        "correct_malicious": correct_mal,
        "total_malicious": total_mal,
        "epochs_trained": epochs,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "lr": lr,
        "batch_size": batch_size,
        "n_parameters": param_count,
    }
    metrics_filename = "metrics.json"
    metrics_path = output_dir / metrics_filename
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"  Metrics saved to: {metrics_path}")

    # Save correctly classified malicious test samples.
    # Guard: y_true/y_pred are aligned to test_data, which silently drops any
    # bytecode that failed CFG extraction (_build_dataset). If that ever happens,
    # zipping against the full test_bytecodes list would misalign predictions and
    # corrupt the attack set — fail loudly instead.
    test_bytecodes = test_benign + test_malicious
    if len(test_bytecodes) != len(y_true):
        raise RuntimeError(
            f"test_correct_malicious alignment broken: {len(test_bytecodes)} "
            f"bytecodes vs {len(y_true)} predictions — a test CFG extraction "
            f"failed. Fix _build_dataset to track surviving indices before saving."
        )
    correct_mal_filename = "test_correct_malicious.txt"
    correct_mal_path = output_dir / correct_mal_filename
    with open(correct_mal_path, "w") as f:
        for i, (bc, label, pred) in enumerate(zip(test_bytecodes, y_true, y_pred)):
            if label == 1 and pred == 1:
                f.write(bc + "\n")
    print(f"  Correct malicious list saved to: {correct_mal_path}")

    # --- Inference speed test ---
    print("\n--- Inference Speed Test (10 samples) ---")
    test_samples = test_bytecodes[:10]
    times = []
    for bc in test_samples:
        t0 = time.time()
        cfg = build_cfg(bc)
        x = cfg_to_feature_matrix(cfg.blocks)
        x = torch.from_numpy(x).to(device)
        x = (x - torch.tensor(feat_mean, device=device)) / (torch.tensor(feat_std, device=device) + 1e-8)

        if cfg.edges:
            src, dst = zip(*cfg.edges)
            edge_index = torch.tensor([list(src), list(dst)], dtype=torch.long, device=device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)

        with torch.no_grad():
            proba = model.predict_proba(x, edge_index, batch_vec)
        elapsed = (time.time() - t0) * 1000
        times.append(elapsed)

    print(f"  Mean: {np.mean(times):.2f}ms, Median: {np.median(times):.2f}ms, "
          f"Max: {np.max(times):.2f}ms")

    print(f"\n=== {model_name} Done ===")


if __name__ == "__main__":
    import argparse as _ap
    _parser = _ap.ArgumentParser(description="Train CFG-GNN classifier")
    _parser.add_argument("--model-type", type=str, default="gcn", choices=["gcn", "gat"],
                         help="GNN architecture: gcn or gat (default: gcn)")
    _parser.add_argument("--train-malicious", type=str, default=None,
                         help="Custom malicious training file (for adversarial training)")
    _parser.add_argument("--output-dir", type=str, default=None,
                         help="Custom output directory (to avoid overwriting C₀)")
    _args = _parser.parse_args()
    train(model_type=_args.model_type,
          train_malicious_override=_args.train_malicious,
          output_dir_override=_args.output_dir)
