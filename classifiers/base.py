"""
Base classifier interface.

All classifiers take raw bytecode hex strings and return
(is_malicious: bool, confidence: float).
"""

from abc import ABC, abstractmethod
from typing import List, Tuple


class BaseClassifier(ABC):
    """Abstract base for bytecode classifiers."""

    name: str = ""

    @abstractmethod
    def predict(self, bytecode: str) -> Tuple[bool, float]:
        """
        Classify a bytecode sample.

        Args:
            bytecode: Hex bytecode string (with or without 0x prefix).

        Returns:
            (is_malicious, confidence) where confidence is 0-1,
            higher = more confident it's malicious.
        """
        ...

    def predict_batch(self, bytecodes: List[str]) -> List[Tuple[bool, float]]:
        """Classify many samples at once.

        Population-based agents (GA) evaluate a whole generation against the
        same classifier, so the per-call model forward dominates: for CNN and
        ECA ~96-98% of predict() is the forward pass. Batching collapses those
        into one call.

        Subclasses override this with a genuinely batched implementation; the
        default is a loop, so any classifier that does not override it keeps
        working unchanged. Overrides MUST return results identical to
        [predict(b) for b in bytecodes] — a differing prediction changes ASR.
        """
        return [self.predict(b) for b in bytecodes]

    def is_evasive(self, bytecode: str) -> bool:
        """Returns True if classified as benign."""
        is_mal, _ = self.predict(bytecode)
        return not is_mal

    def get_confidence(self, bytecode: str) -> float:
        """Return malicious confidence score (0-1)."""
        _, conf = self.predict(bytecode)
        return conf

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name})"


class HardLabelClassifier(BaseClassifier):
    """Wraps a classifier to return only binary predictions (no confidence).

    Hard-label (decision-based) setting: the attacker only observes
    whether a sample is classified as malicious or benign, with no
    continuous confidence score.

    Following Demetrio et al. (2021): f(x) = 0 if benign, f(x) = 1 if
    malicious. Used by ``ga_hard`` (and any other agent invoked with
    ``--hard-label``) to evaluate how much the confidence signal
    contributes to evasion. Random and MAB consume only the binary
    label, so the wrapper is a no-op for them.
    """

    def __init__(self, classifier: BaseClassifier):
        self._inner = classifier
        self.name = classifier.name

    def predict(self, bytecode: str) -> Tuple[bool, float]:
        is_mal, _ = self._inner.predict(bytecode)
        return is_mal, (1.0 if is_mal else 0.0)

    def predict_batch(self, bytecodes: List[str]) -> List[Tuple[bool, float]]:
        """Batch through, then strip confidences — same masking as predict()."""
        return [(is_mal, 1.0 if is_mal else 0.0)
                for is_mal, _ in self._inner.predict_batch(bytecodes)]

    def __repr__(self):
        return f"HardLabelClassifier({self._inner!r})"


class NormalizingClassifier(BaseClassifier):
    """Wraps a classifier to normalize each input first (evm.normalizer).

    Defender-side preprocessing: the attacker queries normalize + classify as
    one black box. If normalize() raises, the raw input is classified, as in
    scripts/normalizer_eval.py.

    flag_refused: an input the normalizer does not finish (status other than
    'ok', or normalize() raises) is labelled malicious with confidence 1.0.
    """

    def __init__(self, classifier: BaseClassifier, flag_refused: bool = False):
        self._inner = classifier
        self.name = classifier.name
        self._flag = flag_refused

    @staticmethod
    def _normalize(bytecode: str) -> Tuple[str, bool]:
        """(normalized bytecode, refused)."""
        from evm.normalizer import normalize
        try:
            out, info = normalize(bytecode)
            return out, info["status"] != "ok"
        except Exception:
            return bytecode, True

    def predict(self, bytecode: str) -> Tuple[bool, float]:
        out, refused = self._normalize(bytecode)
        if self._flag and refused:
            return True, 1.0
        return self._inner.predict(out)

    def predict_batch(self, bytecodes: List[str]) -> List[Tuple[bool, float]]:
        norm = [self._normalize(b) for b in bytecodes]
        keep = [k for k, (_, refused) in enumerate(norm) if not (self._flag and refused)]
        preds = self._inner.predict_batch([norm[k][0] for k in keep]) if keep else []
        out: List[Tuple[bool, float]] = [(True, 1.0)] * len(norm)
        for k, p in zip(keep, preds):
            out[k] = p
        return out

    def __repr__(self):
        return f"NormalizingClassifier({self._inner!r})"


class QueryCountingClassifier(BaseClassifier):
    """Transparent wrapper that counts predict() calls.

    Delegates everything to the wrapped classifier. The only overhead
    is a single integer increment per predict() call.
    """

    def __init__(self, classifier: BaseClassifier):
        self._inner = classifier
        self.name = classifier.name
        self.query_count = 0

    def predict(self, bytecode: str) -> Tuple[bool, float]:
        self.query_count += 1
        return self._inner.predict(bytecode)

    def predict_batch(self, bytecodes: List[str]) -> List[Tuple[bool, float]]:
        """One query per sample, exactly as if predict() had been called in a
        loop — so batching never changes the reported query counts."""
        self.query_count += len(bytecodes)
        return self._inner.predict_batch(bytecodes)

    def reset_count(self) -> int:
        """Reset counter and return the previous count."""
        count = self.query_count
        self.query_count = 0
        return count

    def __repr__(self):
        return f"QueryCountingClassifier({self._inner!r}, queries={self.query_count})"
