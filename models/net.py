"""
models/net.py — IDSNet for FL-IDS.

BUG-5 FIX: Added `use_groupnorm` parameter.
  When use_groupnorm=True (required for Opacus DP-SGD), the network uses
  GroupNorm instead of BatchNorm1d.

  Reason: BatchNorm1d computes statistics across the batch, making per-sample
  gradient isolation (required by Opacus) mathematically ill-defined.
  GroupNorm computes statistics within each sample's own channels, which is
  compatible with per-sample gradient clipping.

  IMPORTANT: Both the global server model AND every client model must be built
  with the same use_groupnorm setting so that state_dict keys match and
  strict=True load_state_dict can be used safely.

Architecture (non-DP, BatchNorm):
  Input(D) → [Linear(256) → BN → ReLU → Dropout(0.3)]
           → [Linear(128) → BN → ReLU → Dropout(0.3)]
           → [Linear(64)  → BN → ReLU → Dropout(0.3)]
           → Linear(num_classes)

Architecture (DP, GroupNorm — Opacus compatible):
  Input(D) → [Linear(256) → GN(8) → ReLU → Dropout(0.3)]
           → [Linear(128) → GN(8) → ReLU → Dropout(0.3)]
           → [Linear(64)  → GN(8) → ReLU → Dropout(0.3)]
           → Linear(num_classes)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import List


def _make_norm_layer(out_dim: int, use_groupnorm: bool) -> nn.Module:
    """
    Return the appropriate normalisation layer.

    GroupNorm parameters:
      num_groups=8  — divides 64, 128, 256 exactly (8 channels per group
                      for 64-unit layers).  Reasonable trade-off between
                      group size and DP-SGD compatibility.
    BatchNorm1d:
      Standard batch normalisation.  NOT compatible with Opacus DP-SGD.
    """
    if use_groupnorm:
        num_groups = min(8, out_dim)   # always divides 64/128/256
        return nn.GroupNorm(num_groups=num_groups, num_channels=out_dim,
                            affine=True)
    return nn.BatchNorm1d(out_dim)


class IDSNet(nn.Module):
    """
    Feedforward DNN for network intrusion detection.

    Args:
        input_dim:     Number of input features.
        num_classes:   Number of output classes.
        hidden:        Hidden layer sizes. Default: [256, 128, 64].
        dropout:       Dropout rate applied after each hidden activation.
        use_groupnorm: If True, use GroupNorm (required for Opacus DP-SGD).
                       If False, use BatchNorm1d (default for non-DP runs).
    """

    def __init__(
        self,
        input_dim:    int,
        num_classes:  int,
        hidden:       List[int] | None = None,
        dropout:      float = 0.3,
        use_groupnorm: bool = False,
    ) -> None:
        super().__init__()
        if hidden is None:
            hidden = [256, 128, 64]

        self.use_groupnorm = use_groupnorm

        layers: list[nn.Module] = []
        in_dim = input_dim
        for out_dim in hidden:
            layers += [
                nn.Linear(in_dim, out_dim, bias=True),
                _make_norm_layer(out_dim, use_groupnorm),
                nn.ReLU(inplace=False),
                nn.Dropout(p=dropout),
            ]
            in_dim = out_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier        = nn.Linear(in_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Float tensor of shape (batch_size, input_dim).
        Returns:
            Logits of shape (batch_size, num_classes). No softmax applied —
            use nn.CrossEntropyLoss which is numerically stable.
        """
        return self.classifier(self.feature_extractor(x))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        norm_type = "GroupNorm" if self.use_groupnorm else "BatchNorm1d"
        return (
            f"{super().__repr__()}\n"
            f"  Norm: {norm_type} | "
            f"Trainable params: {self.count_parameters():,} | "
            f"DP-compatible: {self.use_groupnorm}"
        )


def build_model(
    input_dim:     int,
    num_classes:   int,
    use_groupnorm: bool | None = None,
) -> IDSNet:
    """
    Factory — reads layer config from config.py.

    Args:
        input_dim:     Feature dimensionality (inferred from data at runtime).
        num_classes:   Number of target classes (inferred from data at runtime).
        use_groupnorm: Override normalisation type.  If None, reads cfg.USE_DP:
                         USE_DP=True  → GroupNorm (required for Opacus)
                         USE_DP=False → BatchNorm1d

    Returns:
        An IDSNet instance (not yet moved to a device).
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    import config as cfg

    if use_groupnorm is None:
        use_groupnorm = cfg.USE_DP and cfg.USE_GROUPNORM_FOR_DP

    return IDSNet(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden=cfg.HIDDEN_LAYERS,
        dropout=cfg.DROPOUT_RATE,
        use_groupnorm=use_groupnorm,
    )
