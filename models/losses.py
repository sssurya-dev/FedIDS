"""
models/losses.py — Advanced Loss Functions for Class-Imbalanced Intrusion Detection.

Addresses the severe class imbalance in CIC-IDS2017:
  - Benign / DDoS / DoS represent over 80% of flows.
  - Rare attack classes (Infiltration, Heartbleed, Web Attacks) represent <1%.
  - Standard CrossEntropy causes minority attack gradient signals to be drowned out,
    especially under Differential Privacy (DP-SGD Gaussian perturbation).

Implements:
  1. Standard CrossEntropyLoss
  2. Class-Weighted CrossEntropyLoss:
       w_c = (N / (K * N_c))^power
  3. Focal Loss (Lin et al., 2017):
       FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)
       Down-weights easy dominant negative examples (Benign) to focus gradient on
       hard, rare attack instances.
"""
from __future__ import annotations

import logging
from typing import Optional, Union, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss (Lin et al., 2017).

    Args:
        gamma: Focusing parameter gamma >= 0. Default: 2.0.
        alpha: Weighting factor for each class (tensor of shape [num_classes]) or scalar.
        reduction: 'mean' | 'sum' | 'none'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Unnormalized network output of shape (batch_size, num_classes).
            target: Ground truth class indices of shape (batch_size,).
        """
        # Cross entropy loss without reduction: -log(p_t)
        ce_loss = F.cross_entropy(logits, target, reduction="none")
        # p_t = exp(-ce_loss)
        p_t = torch.exp(-ce_loss)
        # Focal weight = (1 - p_t)^gamma
        focal_weight = (1.0 - p_t) ** self.gamma

        loss = focal_weight * ce_loss

        if self.alpha is not None:
            alpha_factor = self.alpha[target]
            loss = alpha_factor * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_weights(
    class_counts: Union[List[int], np.ndarray, torch.Tensor],
    power: float = 0.5,
    max_weight: float = 50.0,
) -> torch.Tensor:
    """
    Compute smoothed inverse class frequencies:
      w_c = clip( (max(N_c) / N_c) ** power, 1.0, max_weight )
    Normalized so mean weight equals 1.0.
    """
    counts = np.array(class_counts, dtype=np.float64)
    counts = np.maximum(counts, 1.0)  # avoid div by zero
    max_c = np.max(counts)
    raw_weights = (max_c / counts) ** power
    clipped_weights = np.clip(raw_weights, 1.0, max_weight)
    norm_weights = clipped_weights / np.mean(clipped_weights)
    return torch.from_numpy(norm_weights.astype(np.float32))


def get_loss_criterion(
    loss_type: str = "ce",
    num_classes: int = 9,
    class_counts: Optional[Union[List[int], np.ndarray, torch.Tensor]] = None,
    gamma: float = 2.0,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Factory function for loss functions.

    Args:
        loss_type: 'ce' (standard) | 'weighted_ce' | 'focal'
        num_classes: Number of classes
        class_counts: Sample count per class (required for weighted_ce and focal alpha)
        gamma: Focusing parameter for Focal Loss
        device: Target torch device
    """
    loss_type = loss_type.lower().strip()

    if loss_type in ("ce", "cross_entropy"):
        return nn.CrossEntropyLoss()

    weights = None
    if class_counts is not None:
        weights = compute_class_weights(class_counts)
        if device is not None:
            weights = weights.to(device)

    if loss_type in ("weighted_ce", "weighted_cross_entropy"):
        if weights is None:
            log.warning("weighted_ce requested but class_counts is None. Falling back to standard CE.")
            return nn.CrossEntropyLoss()
        return nn.CrossEntropyLoss(weight=weights)

    elif loss_type in ("focal", "focal_loss"):
        return FocalLoss(gamma=gamma, alpha=weights)

    else:
        raise ValueError(
            f"Unknown loss_type='{loss_type}'. Choose 'ce', 'weighted_ce', or 'focal'."
        )
