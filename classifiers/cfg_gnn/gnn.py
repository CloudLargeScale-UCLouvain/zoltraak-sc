"""
GNN models for CFG-based bytecode classification.

Two architectures available, selectable via model_type:

  GCN (Graph Convolutional Network):
    GCNConv(20, 64) -> ReLU -> Dropout
    GCNConv(64, 64) -> ReLU -> Dropout
    GCNConv(64, 32) -> ReLU
    global_mean_pool -> Linear(32, 1) -> Sigmoid

  GAT (Graph Attention Network):
    GATConv(20, 64, heads=4) -> ELU -> Dropout
    GATConv(64*4, 64, heads=4) -> ELU -> Dropout
    GATConv(64*4, 32, heads=1) -> ELU
    global_mean_pool -> Linear(32, 1) -> Sigmoid

Input: per-block opcode category features (20-dim) + edge_index
Output: P(malicious) in [0, 1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool

from classifiers.cfg_gnn.features import NUM_FEATURES


class CFGGCN(nn.Module):
    """3-layer GCN with global mean pooling for graph classification.

    Simple and fast: each layer is a matrix multiply A @ X @ W.
    Lower parameter count, well-suited for small homogeneous graphs.
    """

    def __init__(self, in_dim: int = NUM_FEATURES, hidden_dim: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim // 2)
        self.lin = nn.Linear(hidden_dim // 2, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        """
        Args:
            x: Node feature matrix [total_nodes, in_dim]
            edge_index: Edge index [2, total_edges]
            batch: Batch assignment vector [total_nodes]

        Returns:
            Logits [batch_size, 1] (pre-sigmoid)
        """
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv3(x, edge_index))

        x = global_mean_pool(x, batch)  # [batch_size, hidden//2]
        return self.lin(x)              # [batch_size, 1]

    def predict_proba(self, x, edge_index, batch):
        """Return P(malicious) after sigmoid."""
        logits = self.forward(x, edge_index, batch)
        return torch.sigmoid(logits)


class CFGGAT(nn.Module):
    """3-layer GAT with global mean pooling for graph classification.

    Uses multi-head attention to learn which neighboring blocks are most
    relevant. More expressive than GCN but slower due to per-edge
    attention computation.

    Architecture:
      - Layers 1-2: 4 attention heads, outputs concatenated (hidden * 4)
      - Layer 3: 1 attention head, output averaged (hidden // 2)
    """

    def __init__(self, in_dim: int = NUM_FEATURES, hidden_dim: int = 64,
                 dropout: float = 0.3, heads: int = 4):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout)
        self.conv3 = GATConv(hidden_dim * heads, hidden_dim // 2, heads=1,
                             concat=False, dropout=dropout)
        self.lin = nn.Linear(hidden_dim // 2, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        """
        Args:
            x: Node feature matrix [total_nodes, in_dim]
            edge_index: Edge index [2, total_edges]
            batch: Batch assignment vector [total_nodes]

        Returns:
            Logits [batch_size, 1] (pre-sigmoid)
        """
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv3(x, edge_index))

        x = global_mean_pool(x, batch)  # [batch_size, hidden//2]
        return self.lin(x)              # [batch_size, 1]

    def predict_proba(self, x, edge_index, batch):
        """Return P(malicious) after sigmoid."""
        logits = self.forward(x, edge_index, batch)
        return torch.sigmoid(logits)


def create_model(model_type: str = "gcn", **kwargs) -> nn.Module:
    """Create a GNN model by type.

    Args:
        model_type: "gcn" or "gat".
        **kwargs: Forwarded to the model constructor (in_dim, hidden_dim, dropout).

    Returns:
        CFGGCN or CFGGAT instance.
    """
    if model_type == "gcn":
        return CFGGCN(**kwargs)
    elif model_type == "gat":
        return CFGGAT(**kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Available: gcn, gat")
