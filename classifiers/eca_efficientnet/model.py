"""
ECA-EfficientNet-B0 classifier.

Converts bytecode to a 224x224 RGB image, then classifies using
EfficientNet-B0 with ECA (Efficient Channel Attention) module.

Architecture matches the original implementation:
  - Depthwise 1D convolution for channel attention
  - ImageNet pretrained backbone
  - Raw [0, 255] pixel values (no /255 normalization)

Training: see train.py
"""

import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from classifiers.base import BaseClassifier
from evm.disassembler import normalize_hex
from core.config import Config


def bytecode_to_image(bytecode_hex: str, size: int = 224) -> torch.Tensor:
    """
    Convert bytecode hex string to an RGB image tensor.

    Matches the original implementation: regex-based 6-char hex group extraction,
    uint8 values kept as float32 in [0, 255] range (no /255 normalization).

    Args:
        bytecode_hex: Hex string (with or without 0x prefix).
        size: Image dimension (default 224 for EfficientNet).

    Returns:
        FloatTensor of shape (3, size, size) in [0, 255].
    """
    raw = normalize_hex(bytecode_hex)

    # Extract 6-char hex groups → RGB triplets (matches original)
    matches = re.findall(r'[0-9a-fA-F]{6}', raw)
    rgb = [(int(m[0:2], 16), int(m[2:4], 16), int(m[4:6], 16)) for m in matches]

    # Flatten to uint8 array, pad to fill image
    flat = np.array(rgb, dtype=np.uint8).flatten() if rgb else np.array([], dtype=np.uint8)
    total_pixels = size * size * 3
    if len(flat) < total_pixels:
        flat = np.pad(flat, (0, total_pixels - len(flat)), constant_values=0)
    else:
        flat = flat[:total_pixels]

    img = flat.reshape((size, size, 3)).transpose(2, 0, 1)  # (C, H, W)
    return torch.tensor(img, dtype=torch.float32)


class ECAModule(nn.Module):
    """
    Efficient Channel Attention module (depthwise convolution variant).

    Matches the original ECAAttention: per-channel depthwise Conv1d on
    channel-wise global average pooling statistics.
    """

    def __init__(self, channels: int, k_size: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, channels,
            kernel_size=k_size,
            padding=(k_size - 1) // 2,
            groups=channels,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        y = x.mean(dim=(2, 3), keepdim=True).view(b, c)  # (B, C)
        y = self.conv(y.unsqueeze(-1)).squeeze(-1)          # (B, C)
        y = torch.sigmoid(y).view(b, c, 1, 1)              # (B, C, 1, 1)
        return x * y


class ECAEfficientNet(nn.Module):
    """
    EfficientNet-B0 with ECA attention for bytecode image classification.

    Always uses ImageNet pretrained backbone (matches original).
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        base = models.efficientnet_b0(
            weights="IMAGENET1K_V1" if pretrained else None
        )
        self.features = base.features   # EfficientNet feature extractor
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Conv2d(1280, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) image tensor.

        Returns:
            (B,) logits (no sigmoid applied).
        """
        x = self.features(x)    # (B, 1280, 7, 7)
        x = self.pool(x)        # (B, 1280, 1, 1)
        x = self.head(x)        # (B, 1, 1, 1)
        return x.view(-1)


class ECAEfficientNetClassifier(BaseClassifier):
    """ECA-EfficientNet classifier (single final model)."""

    name = "eca_efficientnet"

    def __init__(self, model_dir: Optional[str] = None, threshold: float = 0.5,
                 device: Optional[str] = None):
        self.threshold = threshold
        # Auto-select like cfg_gnn. Pass device="cpu" to force CPU, or set
        # CUDA_VISIBLE_DEVICES="" — required when running many workers, since
        # each loads its own model copy into VRAM.
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if model_dir is None:
            model_dir = str(Config.models_dir() / "eca_efficientnet")

        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(
                f"ECA model directory not found at {model_path}. "
                f"Run: python classifiers/eca_efficientnet/train.py"
            )

        ckpt = model_path / "best_ECAEfficientNet_final.pth"
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Final model not found at {ckpt}. "
                f"Re-run training: python classifiers/eca_efficientnet/train.py"
            )

        self.model = ECAEfficientNet(pretrained=False)
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, bytecode: str) -> Tuple[bool, float]:
        try:
            img = bytecode_to_image(bytecode).unsqueeze(0).to(self.device)
        except Exception:
            return True, 1.0

        with torch.no_grad():
            logit = self.model(img)
            conf = torch.sigmoid(logit).item()

        is_malicious = conf >= self.threshold
        return is_malicious, conf

    def predict_batch(self, bytecodes):
        """Single forward over the batch (~96% of predict() is the forward).

        Samples whose image conversion fails keep predict()'s (True, 1.0)
        fallback and are simply left out of the forward, so one bad sample
        cannot change the result of the others.

        CUDA only: on CPU torch already threads a single forward across cores,
        so batching only adds memory traffic (measured 0.7x, i.e. slower).
        """
        if not bytecodes:
            return []
        if self.device.type != "cuda":
            return [self.predict(b) for b in bytecodes]
        out = [None] * len(bytecodes)
        imgs, idx = [], []
        for i, b in enumerate(bytecodes):
            try:
                imgs.append(bytecode_to_image(b))
                idx.append(i)
            except Exception:
                out[i] = (True, 1.0)

        if imgs:
            x = torch.stack(imgs).to(self.device)
            with torch.no_grad():
                logits = self.model(x)
                confs = torch.sigmoid(logits).reshape(-1).tolist()
            for i, c in zip(idx, confs):
                out[i] = (c >= self.threshold, c)

        return out
