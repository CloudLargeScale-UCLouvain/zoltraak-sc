"""
Opcode Histogram classifier: Random Forest on 256-bin opcode counts.
"""

from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np

from classifiers.base import BaseClassifier
from classifiers.opcode_histogram.features import bytecode_to_histogram
from core.config import Config


class OpcodeHistogramClassifier(BaseClassifier):
    """Random Forest classifier on opcode frequency histograms."""

    name = "opcode_histogram"

    def __init__(self, model_path: Optional[str] = None, threshold: float = 0.5):
        self.threshold = threshold

        if model_path is None:
            model_path = str(Config.models_dir() / "opcode_histogram" / "rf_model.joblib")

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. "
                f"Run: python classifiers/opcode_histogram/train.py"
            )

        self.model = joblib.load(path)

    def predict(self, bytecode: str) -> Tuple[bool, float]:
        """
        Classify bytecode using opcode histogram + Random Forest.

        Returns:
            (is_malicious, confidence) where confidence is P(malicious).
        """
        hist = bytecode_to_histogram(bytecode).reshape(1, -1)
        proba = self.model.predict_proba(hist)[0]

        # proba[0] = P(benign), proba[1] = P(malicious)
        mal_confidence = float(proba[1])
        is_malicious = mal_confidence >= self.threshold

        return is_malicious, mal_confidence

    def predict_batch(self, bytecodes):
        """One predict_proba over the stacked histograms."""
        if not bytecodes:
            return []
        import numpy as np
        X = np.vstack([bytecode_to_histogram(b).reshape(1, -1) for b in bytecodes])
        proba = self.model.predict_proba(X)
        return [(float(p[1]) >= self.threshold, float(p[1])) for p in proba]
