"""
Train the Forta-style opcode n-gram classifier.

Reproduces Forta's suspicious contract detection approach:
- TF-IDF on opcode sequences (1-gram to 4-gram)
- SGDClassifier with log_loss (logistic regression via SGD)

Run through scripts/train_classifiers.py, which passes the dataset's
train/test files and writes the model to models/<dataset>/<classifier>/.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from classifiers.forta_ngram.features import bytecodes_to_opcode_texts
from core.manager import load_dataset
from core.config import PROJECT_ROOT


def train(train_malicious_override=None, output_dir_override=None, dataset_paths=None):
    """Train Forta n-gram classifier.

    Args:
        train_malicious_override: Custom malicious training file (for adversarial training).
        output_dir_override: Custom output directory (to avoid overwriting C₀ models).
        dataset_paths: Dict with keys train_benign, train_malicious, test_benign, test_malicious.
                       When provided, overrides all default paths.
    """
    print("=== Forta N-gram (TF-IDF + SGD) Training ===\n")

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

    # Extract opcode texts
    print("\nExtracting opcode sequences...")
    t0 = time.time()
    train_texts = bytecodes_to_opcode_texts(train_bytecodes)
    test_texts = bytecodes_to_opcode_texts(test_bytecodes)
    print(f"  Opcode extraction: {time.time() - t0:.1f}s")

    # 5-fold cross-validation.
    # The TF-IDF vectorizer is fit INSIDE each fold (on fold-train only) so the
    # validation fold never contributes to the vocabulary/IDF — otherwise the CV
    # score would be optimistically biased. The shipped vectorizer (below) is fit
    # on the full training set and never sees test.
    print("\n--- 5-Fold Cross-Validation ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(train_texts)), train_labels)):
        fold_vectorizer = TfidfVectorizer(
            ngram_range=(1, 4),
            analyzer="word",
            max_features=50000,
        )
        X_fold_train = fold_vectorizer.fit_transform([train_texts[i] for i in train_idx])
        X_fold_val = fold_vectorizer.transform([train_texts[i] for i in val_idx])
        clf = SGDClassifier(
            loss="log_loss",
            random_state=42,
            max_iter=1000,
            tol=1e-3,
        )
        clf.fit(X_fold_train, train_labels[train_idx])
        val_acc = clf.score(X_fold_val, train_labels[val_idx])
        cv_scores.append(val_acc)
        print(f"  Fold {fold+1}: accuracy={val_acc:.4f}")

    print(f"  Mean CV accuracy: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    # TF-IDF vectorization for the shipped model: fit on full train, apply to test.
    print("\nFitting TF-IDF vectorizer (1-gram to 4-gram)...")
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 4),
        analyzer="word",
        max_features=50000,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    print(f"  TF-IDF fitting: {time.time() - t0:.1f}s")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  X_test shape: {X_test.shape}")

    # Train final model on all training data
    print("\n--- Training final model ---")
    t0 = time.time()
    model = SGDClassifier(
        loss="log_loss",
        random_state=42,
        max_iter=1000,
        tol=1e-3,
    )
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

    # Save model artifacts
    output_dir = Path(output_dir_override) if output_dir_override else PROJECT_ROOT / "models" / "forta_ngram"
    output_dir.mkdir(parents=True, exist_ok=True)

    vectorizer_path = output_dir / "tfidf_vectorizer.joblib"
    clf_path = output_dir / "sgd_classifier.joblib"
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(model, clf_path)
    print(f"\n  Vectorizer saved to: {vectorizer_path}")
    print(f"  Classifier saved to: {clf_path}")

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
        "tfidf_ngram_range": [1, 4],
        "tfidf_max_features": 50000,
        "vocabulary_size": len(vectorizer.vocabulary_),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"  Metrics saved to: {metrics_path}")

    # Save correctly classified malicious test samples
    correct_mal_path = output_dir / "test_correct_malicious.txt"
    with open(correct_mal_path, "w") as f:
        for bc, label, pred in zip(test_bytecodes, test_labels, y_pred):
            if label == 1 and pred == 1:
                f.write(bc + "\n")
    print(f"  Correct malicious list saved to: {correct_mal_path}")

    # Top n-gram features
    print("\n--- Top 20 Most Important N-grams ---")
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    top_mal_idx = np.argsort(coefs)[::-1][:20]
    for rank, idx in enumerate(top_mal_idx):
        print(f"  {rank+1:2d}. {feature_names[idx]:40s} coef={coefs[idx]:.4f}")

    print("\n--- Top 20 Most Benign-Indicating N-grams ---")
    top_ben_idx = np.argsort(coefs)[:20]
    for rank, idx in enumerate(top_ben_idx):
        print(f"  {rank+1:2d}. {feature_names[idx]:40s} coef={coefs[idx]:.4f}")

    print("\n=== Done ===")


if __name__ == "__main__":
    import argparse as _ap
    _parser = _ap.ArgumentParser(description="Train Forta n-gram classifier")
    _parser.add_argument("--train-malicious", type=str, default=None,
                         help="Custom malicious training file (for adversarial training)")
    _parser.add_argument("--output-dir", type=str, default=None,
                         help="Custom output directory (to avoid overwriting C₀)")
    _args = _parser.parse_args()
    train(train_malicious_override=_args.train_malicious,
          output_dir_override=_args.output_dir)
