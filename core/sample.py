"""
Sample representation for EVM bytecode attack targets.
"""

import copy
import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from evm.disassembler import normalize_hex
from evm.validator import EVM_MAX_SIZE


class SampleStatus(Enum):
    PENDING = "pending"
    WORKING = "working"
    EVASIVE = "evasive"
    FAILED = "failed"


class Sample:
    """
    A single bytecode sample being attacked.

    Tracks the original and current bytecode, applied transforms,
    confidence history, and metadata.
    """

    def __init__(self, bytecode: str, name: str = ""):
        """
        Args:
            bytecode: Hex bytecode string (with or without 0x prefix).
            name: Optional sample identifier.
        """
        self._original = normalize_hex(bytecode)
        self._bytecode = self._original
        self.name = name or self._compute_short_hash()
        self.status = SampleStatus.PENDING

        # Attack tracking
        self.transform_history: List[Dict] = []
        self.confidence_history: List[float] = []
        self.step_count: int = 0

    def _compute_short_hash(self) -> str:
        return hashlib.md5(self._original.encode()).hexdigest()[:8]

    @property
    def bytecode(self) -> str:
        """Current bytecode (lowercase hex, no 0x prefix)."""
        return self._bytecode

    @bytecode.setter
    def bytecode(self, value: str):
        self._bytecode = normalize_hex(value)

    @property
    def original_bytecode(self) -> str:
        return self._original

    @property
    def original_size(self) -> int:
        """Original bytecode size in bytes."""
        return len(self._original) // 2

    @property
    def current_size(self) -> int:
        """Current bytecode size in bytes."""
        return len(self._bytecode) // 2

    @property
    def size_increase(self) -> int:
        """Bytes added so far."""
        return self.current_size - self.original_size

    @property
    def remaining_budget(self) -> int:
        """Bytes remaining before 24KB limit."""
        return max(0, EVM_MAX_SIZE - self.current_size)

    def clone(self) -> "Sample":
        """Deep copy of this sample."""
        return copy.deepcopy(self)

    def reset(self):
        """Revert to original bytecode and clear history."""
        self._bytecode = self._original
        self.transform_history.clear()
        self.confidence_history.clear()
        self.step_count = 0
        self.status = SampleStatus.PENDING

    def record_transform(self, transform_name: str, bytes_added: int,
                         conf_before: float, conf_after: float,
                         record: Optional[Dict] = None):
        """Record a transform application."""
        self.transform_history.append({
            "step": self.step_count,
            "transform": transform_name,
            "bytes_added": bytes_added,
            "confidence_before": conf_before,
            "confidence_after": conf_after,
            "record": record,
        })
        self.confidence_history.append(conf_after)
        self.step_count += 1

    def get_applied_transform_names(self) -> List[str]:
        """List of transform names applied so far."""
        return [t["transform"] for t in self.transform_history]

    def to_dict(self) -> Dict:
        """Serialize sample metadata to dict."""
        return {
            "name": self.name,
            "status": self.status.value,
            "original_size": self.original_size,
            "current_size": self.current_size,
            "size_increase": self.size_increase,
            "step_count": self.step_count,
            "transforms": self.get_applied_transform_names(),
            "confidence_history": self.confidence_history,
        }

    def save(self, path: Path):
        """Save current bytecode and metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save bytecode
        path.write_text(self._bytecode)
        # Save metadata
        meta_path = path.with_suffix(".json")
        meta_path.write_text(json.dumps(self.to_dict(), indent=2))

    def __repr__(self) -> str:
        return (
            f"Sample({self.name}, {self.current_size}B, "
            f"status={self.status.value}, steps={self.step_count})"
        )
