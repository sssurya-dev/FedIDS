"""
models/net.py — Lightweight DNN for FL-IDS.

Architecture:
  Input(D) → [Linear(256) → BN → ReLU → Dropout(0.3)]
           → [Linear(128) → BN → ReLU → Dropout(0.3)]
           → [Linear(64)  → BN → ReLU → Dropout(0.3)]
           → Linear(num_classes)

Design rationale:
  - BatchNorm before activation stabilises training on heterogeneous
    client data (non-IID distributions shift local feature statistics).
  - Dropout(0.3) provides regularisation for the imbalanced attack classes.
  - No softmax in forward() — use nn.CrossEntropyLoss (numerically stable).
  - weight_init applies Kaiming-normal for ReLU layers.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import List

class IDSNet(nn.Module):
    """
    Feedforward DNN for network intrusion detection.

    Args:
        input_dim:   Number of input features.
        num_classes: Number of output classes.
        hidden:      Hidden layer sizes. Default: [256, 128, 64].
        dropout:     Dropout rate applied after each hidden activation.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden: List[int] | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden is None:
            hidden = [256, 128, 64]

        layers: list[nn.Module] = []
        in_dim = input_dim
        for out_dim in hidden:
            layers += [
                nn.Linear(in_dim, out_dim, bias=False),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(inplace=False),
                nn.Dropout(p=dropout),
            ]
            in_dim = out_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Float tensor of shape (batch_size, input_dim).
        Returns:
            Logits of shape (batch_size, num_classes).
        """
        features = self.feature_extractor(x)
        return self.classifier(features)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        base = super().__repr__()
        return f"{base}\n  Trainable params: {self.count_parameters():,}"

def build_model(input_dim: int, num_classes: int) -> IDSNet:
    """
    Factory function — reads hidden layer config from config.py.

    Args:
        input_dim:   Feature dimensionality (inferred from data at runtime).
        num_classes: Number of target classes (inferred from data at runtime).
    Returns:
        An IDSNet instance (not yet moved to a device).
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    import config as cfg

    return IDSNet(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden=cfg.HIDDEN_LAYERS,
        dropout=cfg.DROPOUT_RATE,
    )
