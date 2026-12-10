"""
CFG-GNN classifier: GCN or GAT on control flow graph with per-block opcode stats.

Two classifier names map to this module:
  - "gcn_cfg" -> CfgGnnClassifier(model_type="gcn")
  - "gat_cfg" -> CfgGnnClassifier(model_type="gat")

Both share the same CFG builder and feature extraction — only the GNN
architecture differs.
"""

from pathlib import Path
from typing import Optional, Tuple

import torch
from torch_geometric.data import Data

from classifiers.base import BaseClassifier
from classifiers.cfg_gnn.cfg_builder import build_cfg
from classifiers.cfg_gnn.features import cfg_to_feature_matrix, NUM_FEATURES
from classifiers.cfg_gnn.gnn import create_model
from core.config import Config


# Default model directories per model type (matches classifier name)
_MODEL_DIRS = {
    "gcn": "gcn_cfg",
    "gat": "gat_cfg",
}


def _bytecode_to_graph(bytecode_hex: str) -> Data:
    """
    Convert raw bytecode to a PyG Data object.

    Builds the CFG, extracts per-block features, and constructs edge_index.
    """
    cfg = build_cfg(bytecode_hex)
    x = cfg_to_feature_matrix(cfg.blocks)
    x = torch.from_numpy(x)

    if cfg.edges:
        src, dst = zip(*cfg.edges)
        edge_index = torch.tensor([list(src), list(dst)], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    return Data(x=x, edge_index=edge_index)


class CfgGnnClassifier(BaseClassifier):
    """GNN classifier on CFG with per-block opcode statistics.

    Supports both GCN and GAT architectures via model_type parameter.
    """

    name = "cfg_gnn"  # overridden per-instance below

    def __init__(self, model_type: str = "gcn", model_path: Optional[str] = None,
                 threshold: float = 0.5, device: Optional[str] = None):
        self.model_type = model_type
        self.name = f"{model_type}_cfg"
        self.threshold = threshold

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if model_path is None:
            model_dir = _MODEL_DIRS.get(model_type, f"{model_type}_cfg")
            model_path = str(Config.models_dir() / model_dir / "model.pt")

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. "
                f"Run: python classifiers/cfg_gnn/train.py --model-type {model_type}"
            )

        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model = create_model(
            model_type=checkpoint.get("model_type", model_type),
            in_dim=checkpoint.get("in_dim", NUM_FEATURES),
            hidden_dim=checkpoint.get("hidden_dim", 64),
            dropout=checkpoint.get("dropout", 0.0),  # no dropout at inference
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Feature normalization stats (computed during training)
        self._feat_mean = checkpoint.get("feat_mean")
        self._feat_std = checkpoint.get("feat_std")
        if self._feat_mean is not None:
            self._feat_mean = torch.tensor(self._feat_mean, dtype=torch.float32,
                                           device=self.device)
            self._feat_std = torch.tensor(self._feat_std, dtype=torch.float32,
                                          device=self.device)

    @torch.no_grad()
    def predict(self, bytecode: str) -> Tuple[bool, float]:
        """
        Classify bytecode via CFG -> GNN.

        Returns:
            (is_malicious, confidence) where confidence is P(malicious).
        """
        data = _bytecode_to_graph(bytecode)
        data.batch = torch.zeros(data.x.size(0), dtype=torch.long, device=self.device)
        data.x = data.x.to(self.device)
        data.edge_index = data.edge_index.to(self.device)

        # Normalize features
        if self._feat_mean is not None:
            data.x = (data.x - self._feat_mean) / (self._feat_std + 1e-8)

        proba = self.model.predict_proba(data.x, data.edge_index, data.batch)
        confidence = float(proba.item())
        is_malicious = confidence >= self.threshold

        return is_malicious, confidence

    def predict_batch(self, bytecodes):
        """Batch several CFGs into one disconnected graph, then one forward.

        Node features are concatenated and each graph's edge_index is shifted
        by the running node offset, so the graphs stay disconnected and global
        pooling (via the batch vector) yields one probability per graph —
        identical to running them one at a time.

        Upside here is smaller than for CNN/ECA (~half of predict() is CFG
        construction, which stays per-sample), but still worthwhile.
        """
        if not bytecodes:
            return []

        xs, edges, batch_vec, offset = [], [], [], 0
        for i, bc in enumerate(bytecodes):
            data = _bytecode_to_graph(bc)
            n = data.x.size(0)
            xs.append(data.x)
            if data.edge_index.numel():
                edges.append(data.edge_index + offset)
            batch_vec.append(torch.full((n,), i, dtype=torch.long))
            offset += n

        x = torch.cat(xs, dim=0).to(self.device)
        edge_index = (torch.cat(edges, dim=1).to(self.device) if edges
                      else torch.zeros((2, 0), dtype=torch.long, device=self.device))
        batch = torch.cat(batch_vec).to(self.device)

        if self._feat_mean is not None:
            x = (x - self._feat_mean) / (self._feat_std + 1e-8)

        proba = self.model.predict_proba(x, edge_index, batch).reshape(-1).tolist()
        return [(float(p) >= self.threshold, float(p)) for p in proba]
