from __future__ import annotations

from typing import Dict, Tuple

import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F

from .refiner import EchoSafeRefiner, RefineConfig


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, use_dropout: bool = True) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        if use_dropout:
            x = self.dropout(x)
        return self.fc2(x)


class EchoSafeGAD(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        refine_cfg: RefineConfig | None = None,
    ) -> None:
        super().__init__()
        self.encoder = MLP(in_dim, hidden_dim, hidden_dim, dropout)
        self.refiner = EchoSafeRefiner(refine_cfg or RefineConfig())
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, graph: dgl.DGLGraph, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        encoded_nodes = self.encoder(x)

        def encode_masked_features(masked_features: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return self.encoder(masked_features, use_dropout=False)

        refined_nodes, diagnostics = self.refiner(
            graph=graph,
            encoded_nodes=encoded_nodes,
            input_features=x,
            encode_masked_features=encode_masked_features,
        )
        logits = self.head(refined_nodes).squeeze(-1)
        return logits, diagnostics
