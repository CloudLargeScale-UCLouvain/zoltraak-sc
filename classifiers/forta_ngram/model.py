"""
Forta-style opcode n-gram classifier: TF-IDF + SGDClassifier (logistic regression).

Reproduces the approach from Forta's suspicious contract detection bot:
- Disassemble bytecode to opcode names (drop operands)
- TF-IDF with unigrams through 4-grams
- SGDClassifier with log_loss (equivalent to logistic regression with SGD)

Reference:
    https://forta.org/blog/how-fortas-predictive-ml-models-detect-attacks-before-exploitation
"""

from pathlib import Path
from typing import Optional, Tuple

import joblib

from classifiers.base import BaseClassifier
from classifiers.forta_ngram.features import bytecode_to_opcode_text
from core.config import Config


class FortaNgramClassifier(BaseClassifier):
    """TF-IDF + SGDClassifier on opcode n-grams (Forta-style)."""

    name = "forta_ngram"

    def __init__(self, model_dir: Optional[str] = None, threshold: float = 0.5):
        self.threshold = threshold

        if model_dir is None:
            model_dir = str(Config.models_dir() / "forta_ngram")

        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Forta model directory not found at {model_path}. "
                f"Run: python classifiers/forta_ngram/train.py"
            )

        vectorizer_path = model_path / "tfidf_vectorizer.joblib"
        clf_path = model_path / "sgd_classifier.joblib"

        if not vectorizer_path.exists() or not clf_path.exists():
            raise FileNotFoundError(
                f"Model files not found in {model_path}. "
                f"Run: python classifiers/forta_ngram/train.py"
            )

        self.vectorizer = joblib.load(vectorizer_path)
        self.model = joblib.load(clf_path)

    def predict(self, bytecode: str) -> Tuple[bool, float]:
        """
        Classify bytecode using opcode n-gram TF-IDF + logistic regression.

        Returns:
            (is_malicious, confidence) where confidence is P(malicious).
        """
        text = bytecode_to_opcode_text(bytecode)
        X = self.vectorizer.transform([text])
        proba = self.model.predict_proba(X)[0]

        # proba[0] = P(benign), proba[1] = P(malicious)
        mal_confidence = float(proba[1])
        is_malicious = mal_confidence >= self.threshold

        return is_malicious, mal_confidence

    def predict_batch(self, bytecodes):
        """One TF-IDF transform + one predict_proba over the whole batch."""
        if not bytecodes:
            return []
        X = self.vectorizer.transform([bytecode_to_opcode_text(b) for b in bytecodes])
        proba = self.model.predict_proba(X)
        return [(float(p[1]) >= self.threshold, float(p[1])) for p in proba]
