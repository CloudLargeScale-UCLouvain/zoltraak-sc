"""
Train the opcode histogram Random Forest classifier.

Run through scripts/train_classifiers.py, which passes the dataset's
train/test files and writes the model to models/<dataset>/<classifier>/.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from classifiers.opcode_histogram.features import bytecodes_to_features, OPCODE_NAMES
from core.manager import load_dataset
from core.config import PROJECT_ROOT


def train(train_malicious_override=None, output_dir_override=None, dataset_paths=None):
    """Train opcode histogram RF.

    Args:
        train_malicious_override: Custom malicious training file (for adversarial training).
        output_dir_override: Custom output directory (to avoid overwriting C₀ models).
        dataset_paths: Dict with keys train_benign, train_malicious, test_benign, test_malicious.
                       When provided, overrides all default paths.
    """
    print("=== Opcode Histogram RF Training ===\n")

    # Paths
    if dataset_paths:
        train_benign = dataset_paths["train_benign"]
        train_malicious = train_malicious_override or dataset_paths["train_malicious"]
        test_benign = dataset_paths["test_benign"]
        test_malicious = dataset_paths["test_malicious"]
    else:
        raise ValueError("dataset_paths is required (use scripts/train_classifiers.py)")

    # Load data
    print("Loading training data...")
    train_bytecodes, train_labels = load_dataset(train_benign, train_malicious)
    print(f"  Training: {len(train_bytecodes)} samples "
          f"({sum(train_labels == 0)} benign, {sum(train_labels == 1)} malicious)")

    print("Loading test data...")
    test_bytecodes, test_labels = load_dataset(test_benign, test_malicious)
    print(f"  Test: {len(test_bytecodes)} samples "
          f"({sum(test_labels == 0)} benign, {sum(test_labels == 1)} malicious)")

    # Extract features
    print("\nExtracting features (256-bin opcode histograms)...")
    t0 = time.time()
    X_train = bytecodes_to_features(train_bytecodes)
    X_test = bytecodes_to_features(test_bytecodes)
    print(f"  Feature extraction: {time.time() - t0:.1f}s")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  X_test shape: {X_test.shape}")

    # 5-fold cross-validation
    print("\n--- 5-Fold Cross-Validation ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, train_labels)):
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train[train_idx], train_labels[train_idx])
        val_acc = rf.score(X_train[val_idx], train_labels[val_idx])
        cv_scores.append(val_acc)
        print(f"  Fold {fold+1}: accuracy={val_acc:.4f}")

    print(f"  Mean CV accuracy: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    # Train final model on all training data
    print("\n--- Training final model ---")
    t0 = time.time()
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, train_labels)
    print(f"  Training time: {time.time() - t0:.1f}s")

    # Evaluate on test set
    print("\n--- Test Set Evaluation ---")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(test_labels, y_pred)
    precision = precision_score(test_labels, y_pred)
    recall = recall_score(test_labels, y_pred)
    f1 = f1_score(test_labels, y_pred)
    auc = roc_auc_score(test_labels, y_proba)
    cm = confusion_matrix(test_labels, y_pred)

    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
    print(f"    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")

    print(f"\n{classification_report(test_labels, y_pred, target_names=['benign', 'malicious'])}")

    # Count correctly classified malicious (for attack dataset)
    correct_mal = sum((y_pred == 1) & (test_labels == 1))
    total_mal = sum(test_labels == 1)
    print(f"  Correctly classified malicious: {correct_mal}/{total_mal}")

    # Save model
    output_dir = Path(output_dir_override) if output_dir_override else PROJECT_ROOT / "models" / "opcode_histogram"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "rf_model.joblib"
    joblib.dump(model, model_path)
    print(f"\n  Model saved to: {model_path}")

    # Save opcode names for reference
    names_path = output_dir / "opcode_names.json"
    names_path.write_text(json.dumps(OPCODE_NAMES))

    # Save metrics
    metrics = {
        "cv_accuracy_mean": round(float(np.mean(cv_scores)), 4),
        "cv_accuracy_std": round(float(np.std(cv_scores)), 4),
        "test_accuracy": round(accuracy, 4),
        "test_precision": round(precision, 4),
        "test_recall": round(recall, 4),
        "test_f1": round(f1, 4),
        "test_auc_roc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
        "n_train": len(train_bytecodes),
        "n_test": len(test_bytecodes),
        "correct_malicious": int(correct_mal),
        "total_malicious": int(total_mal),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"  Metrics saved to: {metrics_path}")

    # Save correctly classified malicious test samples
    correct_mal_path = output_dir / "test_correct_malicious.txt"
    with open(correct_mal_path, "w") as f:
        for i, (bc, label, pred) in enumerate(zip(test_bytecodes, test_labels, y_pred)):
            if label == 1 and pred == 1:
                f.write(bc + "\n")
    print(f"  Correct malicious list saved to: {correct_mal_path}")

    # Top feature importances
    print("\n--- Top 20 Feature Importances ---")
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:20]
    for rank, idx in enumerate(top_idx):
        print(f"  {rank+1:2d}. {OPCODE_NAMES[idx]:15s} (0x{idx:02x}): {importances[idx]:.4f}")

    print("\n=== Done ===")


if __name__ == "__main__":
    import argparse as _ap
    _parser = _ap.ArgumentParser(description="Train opcode histogram RF")
    _parser.add_argument("--train-malicious", type=str, default=None,
                         help="Custom malicious training file (for adversarial training)")
    _parser.add_argument("--output-dir", type=str, default=None,
                         help="Custom output directory (to avoid overwriting C₀)")
    _args = _parser.parse_args()
    train(train_malicious_override=_args.train_malicious,
          output_dir_override=_args.output_dir)
