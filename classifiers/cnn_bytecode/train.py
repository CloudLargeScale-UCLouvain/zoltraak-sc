"""
Train the 1D CNN bytecode classifier.

Usage:
    python scripts/train_classifiers.py --dataset <dataset> --classifier cnn_bytecode

Standard methodology: k-fold CV for performance estimation, then retrain
a single final model on the full training set with the same hyperparameters.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from classifiers.cnn_bytecode.model import BytecodeCNN, bytecode_to_tensor, MAX_LEN
from core.manager import load_dataset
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


class BytecodeDataset(Dataset):
    """Lazy-loading dataset for bytecode samples."""

    def __init__(self, bytecodes: list, labels: np.ndarray):
        self.bytecodes = bytecodes
        self.labels = labels

    def __len__(self):
        return len(self.bytecodes)

    def __getitem__(self, idx):
        x = bytecode_to_tensor(self.bytecodes[idx])
        y = torch.FloatTensor([self.labels[idx]])
        return x, y


def train_fold(model, train_loader, val_loader, device, epochs, lr, patience):
    """Train one fold with early stopping."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    model.to(device)

    best_val_acc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validate
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                all_preds.extend(preds.cpu().numpy().flatten())
                all_labels.extend(y.cpu().numpy().flatten())
                all_probs.extend(probs.cpu().numpy().flatten())

        val_acc = accuracy_score(all_labels, all_preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:3d}: loss={train_loss/len(train_loader):.4f}, "
                  f"val_acc={val_acc:.4f}, best={best_val_acc:.4f}")

        if patience_counter >= patience:
            print(f"    Early stopping at epoch {epoch+1}")
            break

    return best_state, best_val_acc


def train(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default=None,
                        help="Device (default: auto-detect GPU)")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--train-benign", type=str, required=True,
                        help="Custom benign training file")
    parser.add_argument("--train-malicious", type=str, required=True,
                        help="Custom malicious training file (for adversarial training)")
    parser.add_argument("--test-benign", type=str, required=True,
                        help="Custom benign test file")
    parser.add_argument("--test-malicious", type=str, required=True,
                        help="Custom malicious test file")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Custom output directory (to avoid overwriting C₀)")
    args = parser.parse_args(argv if argv is not None else [])

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    set_seed(42)
    print(f"=== CNN Bytecode Training (device={device}) ===\n")

    # Load data
    train_benign = args.train_benign
    train_malicious = args.train_malicious
    test_benign = args.test_benign
    test_malicious = args.test_malicious

    train_bytecodes, train_labels = load_dataset(train_benign, train_malicious)
    test_bytecodes, test_labels = load_dataset(test_benign, test_malicious)

    print(f"Training: {len(train_bytecodes)} samples")
    print(f"Test: {len(test_bytecodes)} samples")

    # K-fold CV
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    fold_accs = []

    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "models" / "cnn_bytecode"
    output_dir.mkdir(parents=True, exist_ok=True)

    for fold, (train_idx, val_idx) in enumerate(skf.split(train_bytecodes, train_labels)):
        print(f"\n--- Fold {fold+1}/{args.n_folds} ---")

        fold_train_bc = [train_bytecodes[i] for i in train_idx]
        fold_train_labels = train_labels[train_idx]
        fold_val_bc = [train_bytecodes[i] for i in val_idx]
        fold_val_labels = train_labels[val_idx]

        train_ds = BytecodeDataset(fold_train_bc, fold_train_labels)
        val_ds = BytecodeDataset(fold_val_bc, fold_val_labels)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        model = BytecodeCNN()
        best_state, best_acc = train_fold(
            model, train_loader, val_loader, device,
            args.epochs, args.lr, args.patience
        )
        fold_accs.append(best_acc)

        # Save best model for this fold
        ckpt_path = output_dir / f"best_cnn_fold{fold}.pth"
        torch.save(best_state, ckpt_path)
        print(f"  Fold {fold+1} best val_acc: {best_acc:.4f} -> saved to {ckpt_path}")

    print(f"\nMean CV accuracy: {np.mean(fold_accs):.4f} (+/- {np.std(fold_accs):.4f})")

    # Retrain final model on full training set
    print("\n--- Final Model: Retrain on Full Training Set ---")
    full_train_ds = BytecodeDataset(train_bytecodes, train_labels)

    # Use 10% of training data as held-out validation for early stopping
    n_val = max(1, int(len(train_bytecodes) * 0.1))
    n_train = len(train_bytecodes) - n_val
    rng = torch.Generator().manual_seed(42)
    full_train_subset, full_val_subset = torch.utils.data.random_split(
        full_train_ds, [n_train, n_val], generator=rng
    )
    full_train_loader = DataLoader(full_train_subset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    full_val_loader = DataLoader(full_val_subset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    final_model = BytecodeCNN()
    final_state, final_val_acc = train_fold(
        final_model, full_train_loader, full_val_loader, device,
        args.epochs, args.lr, args.patience
    )
    final_path = output_dir / "best_cnn_final.pth"
    torch.save(final_state, final_path)
    print(f"  Final model val_acc: {final_val_acc:.4f} -> saved to {final_path}")

    # Evaluate on test set using final model
    print("\n--- Test Set Evaluation (single model) ---")
    test_ds = BytecodeDataset(test_bytecodes, test_labels)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    final_model = BytecodeCNN()
    final_model.load_state_dict(torch.load(final_path, map_location=device))
    final_model.to(device)
    final_model.eval()

    all_probs = []
    all_labels_list = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = final_model(x)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels_list.extend(y.numpy().flatten())

    all_probs = np.array(all_probs)
    all_labels_arr = np.array(all_labels_list)
    all_preds = (all_probs >= 0.5).astype(int)

    acc = accuracy_score(all_labels_arr, all_preds)
    f1 = f1_score(all_labels_arr, all_preds)
    auc = roc_auc_score(all_labels_arr, all_probs)

    print(f"  Test accuracy:  {acc:.4f}")
    print(f"  Test F1:        {f1:.4f}")
    print(f"  Test AUC-ROC:   {auc:.4f}")

    # Count correctly classified malicious
    correct_mal = int(sum((all_preds == 1) & (all_labels_arr == 1)))
    total_mal = int(sum(all_labels_arr == 1))
    print(f"  Correctly classified malicious: {correct_mal}/{total_mal}")

    # Save correctly classified malicious test samples
    correct_mal_path = output_dir / "test_correct_malicious.txt"
    with open(correct_mal_path, "w") as f:
        for bc, lab, pred in zip(test_bytecodes, all_labels_arr, all_preds):
            if lab == 1 and pred == 1:
                f.write(bc + "\n")
    print(f"  Correct malicious list saved to: {correct_mal_path}")

    # Save metrics
    metrics = {
        "cv_accuracies": [round(a, 4) for a in fold_accs],
        "cv_mean": round(float(np.mean(fold_accs)), 4),
        "test_accuracy": round(acc, 4),
        "test_f1": round(f1, 4),
        "test_auc_roc": round(auc, 4),
        "correct_malicious": correct_mal,
        "total_malicious": total_mal,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n=== Done ===")


if __name__ == "__main__":
    import sys as _sys
    train(_sys.argv[1:])
