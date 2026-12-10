"""
Sample manager: loads datasets, tracks sample status.
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np

from core.sample import Sample, SampleStatus
from evm.disassembler import normalize_hex
from evm.validator import is_valid_hex


class SampleManager:
    """Manages a collection of samples for attack."""

    def __init__(self):
        self.samples: List[Sample] = []

    def load_from_txt(self, path: str, label: str = "") -> List[Sample]:
        """
        Load bytecodes from a text file (one per line, 0x prefix allowed).

        Args:
            path: Path to the text file.
            label: Optional label prefix for sample names.

        Returns:
            List of loaded Sample objects.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        loaded = []
        with open(path) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if not is_valid_hex(line):
                    continue
                name = f"{label}_{i:04d}" if label else f"sample_{i:04d}"
                sample = Sample(bytecode=line, name=name)
                loaded.append(sample)

        self.samples.extend(loaded)
        return loaded

    def get_pending(self) -> List[Sample]:
        """Get all samples with PENDING status."""
        return [s for s in self.samples if s.status == SampleStatus.PENDING]

    def get_by_status(self, status: SampleStatus) -> List[Sample]:
        return [s for s in self.samples if s.status == status]

    def count_by_status(self, status: SampleStatus) -> int:
        return len(self.get_by_status(status))

    def mark_evasive(self, sample: Sample):
        sample.status = SampleStatus.EVASIVE

    def mark_failed(self, sample: Sample):
        sample.status = SampleStatus.FAILED

    @property
    def evasion_rate(self) -> float:
        total = len(self.samples)
        if total == 0:
            return 0.0
        return self.count_by_status(SampleStatus.EVASIVE) / total

    def summary(self) -> str:
        total = len(self.samples)
        evasive = self.count_by_status(SampleStatus.EVASIVE)
        failed = self.count_by_status(SampleStatus.FAILED)
        pending = self.count_by_status(SampleStatus.PENDING)
        return (
            f"Samples: {total} total, {evasive} evasive ({self.evasion_rate:.1%}), "
            f"{failed} failed, {pending} pending"
        )


def load_dataset(benign_path: str, malicious_path: str) -> Tuple[List[str], np.ndarray]:
    """
    Load benign and malicious bytecodes for classifier training.

    Returns:
        (bytecodes, labels) where labels is 0=benign, 1=malicious.
    """
    bytecodes = []
    labels = []

    for path, label in [(benign_path, 0), (malicious_path, 1)]:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and is_valid_hex(line):
                    bytecodes.append(normalize_hex(line))
                    labels.append(label)

    return bytecodes, np.array(labels, dtype=np.int64)
