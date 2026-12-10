"""
1D CNN classifier on raw bytecode bytes.

Inspired by MalConv for PE malware detection, adapted for EVM bytecode.
Input: raw bytecode bytes as uint8 sequence, padded/truncated to fixed length.
Architecture: Embedding(256, 8) -> 3x Conv1d -> AdaptiveMaxPool -> FC -> sigmoid.
"""

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

from classifiers.base import BaseClassifier
from evm.disassembler import normalize_hex, hex_to_bytes
from core.config import Config


MAX_LEN = 24576  # EIP-170 max contract size (full coverage, no truncation vulnerability)


def bytecode_to_tensor(bytecode_hex: str, max_len: int = MAX_LEN) -> torch.LongTensor:
    """
    Convert hex bytecode to a uint8 tensor of fixed length.

    Args:
        bytecode_hex: Hex bytecode string (with or without 0x prefix).
        max_len: Fixed output length. Shorter bytecodes are zero-padded,
                 longer ones are truncated.

    Returns:
        LongTensor of shape (max_len,) with byte values 0-255.
    """
    raw = normalize_hex(bytecode_hex)
    byte_vals = hex_to_bytes(raw)

    # Truncate or pad
    if len(byte_vals) > max_len:
        byte_vals = byte_vals[:max_len]
    elif len(byte_vals) < max_len:
        byte_vals = byte_vals + [0] * (max_len - len(byte_vals))

    return torch.LongTensor(byte_vals)


class BytecodeCNN(nn.Module):
    """
    1D CNN for bytecode classification.

    Architecture:
        Embedding(256, embed_dim) -> Conv1d x3 -> AdaptiveMaxPool1d(1) ->
        FC(num_filters, 64) -> ReLU -> FC(64, 1) -> Sigmoid
    """

    def __init__(self, max_len: int = MAX_LEN, embed_dim: int = 8,
                 num_filters: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(256, embed_dim, padding_idx=0)

        self.convs = nn.Sequential(
            nn.Conv1d(embed_dim, num_filters, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(num_filters, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.LongTensor) -> torch.Tensor:
        """
        Args:
            x: (batch, max_len) LongTensor of byte values.

        Returns:
            (batch, 1) logits (pre-sigmoid).
        """
        # (batch, max_len) -> (batch, max_len, embed_dim)
        emb = self.embedding(x)
        # -> (batch, embed_dim, max_len) for Conv1d
        emb = emb.permute(0, 2, 1)
        # -> (batch, num_filters, max_len)
        features = self.convs(emb)
        # -> (batch, num_filters, 1) -> (batch, num_filters)
        pooled = self.pool(features).squeeze(-1)
        # -> (batch, 1)
        return self.classifier(pooled)


class BytecodeCNNClassifier(BaseClassifier):
    """CNN classifier wrapper for inference (single final model)."""

    name = "cnn_bytecode"

    def __init__(self, model_dir: Optional[str] = None, threshold: float = 0.5,
                 device: Optional[str] = None):
        self.threshold = threshold
        # Auto-select like cfg_gnn: this also enables the batched predict_batch
        # path below, which is CUDA-only. Pass device="cpu" to force CPU, or set
        # CUDA_VISIBLE_DEVICES="" — required when running many workers, since
        # each loads its own model copy into VRAM.
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if model_dir is None:
            model_dir = str(Config.models_dir() / "cnn_bytecode")

        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(
                f"CNN model directory not found at {model_path}. "
                f"Run: python classifiers/cnn_bytecode/train.py"
            )

        ckpt = model_path / "best_cnn_final.pth"
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Final model not found at {ckpt}. "
                f"Re-run training: python classifiers/cnn_bytecode/train.py"
            )

        self.model = BytecodeCNN()
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, bytecode: str) -> Tuple[bool, float]:
        x = bytecode_to_tensor(bytecode).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logit = self.model(x)
            conf = torch.sigmoid(logit).item()

        is_malicious = conf >= self.threshold
        return is_malicious, conf

    def predict_batch(self, bytecodes):
        """Single forward over the whole batch (~98% of predict() is the
        forward pass here, so this is where GA's population evaluation wins).

        CUDA only: a batch-1 forward on GPU is dominated by kernel-launch
        overhead, which batching removes. On CPU torch already threads a single
        forward across cores, so batching only adds memory traffic — measured
        0.8x, i.e. slower — hence the fallback.
        """
        if not bytecodes:
            return []
        if self.device.type != "cuda":
            return [self.predict(b) for b in bytecodes]
        x = torch.stack([bytecode_to_tensor(b) for b in bytecodes]).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            confs = torch.sigmoid(logits).reshape(-1).tolist()

        return [(c >= self.threshold, c) for c in confs]
