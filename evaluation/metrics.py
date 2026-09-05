"""
evaluation/metrics.py — Comprehensive evaluation for FL-IDS.

Computes:
  - Accuracy, Macro F1, Precision, Recall (weighted + macro)
  - Per-class breakdown
  - Confusion matrix
  - Communication cost estimate (MB)
  - Training time tracking
"""
from __future__ import annotations

import time
import logging
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

log = logging.getLogger(__name__)

@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: list[str] | None = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a model on a DataLoader.

    Returns a dict with:
        accuracy, macro_f1, macro_precision, macro_recall,
        weighted_f1, weighted_precision, weighted_recall,
        y_true, y_pred, report (str), confusion_matrix (ndarray)
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        preds = logits.argmax(dim=1)

        total_loss += loss.item() * len(y_batch)
        total_samples += len(y_batch)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y_batch.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    avg_loss = total_loss / max(total_samples, 1)

    accuracy       = float(accuracy_score(y_true, y_pred))
    macro_f1       = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
    macro_prec     = float(precision_score(y_true, y_pred, average="macro",    zero_division=0))
    macro_rec      = float(recall_score(y_true, y_pred, average="macro",    zero_division=0))
    weighted_f1    = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_prec  = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_rec   = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    if verbose:
        log.info("Accuracy: %.4f | Macro F1: %.4f | Loss: %.4f",
                 accuracy, macro_f1, avg_loss)
        log.info("Classification Report:\n%s", report)

    return {
        "accuracy":          accuracy,
        "loss":              avg_loss,
        "macro_f1":          macro_f1,
        "macro_precision":   macro_prec,
        "macro_recall":      macro_rec,
        "weighted_f1":       weighted_f1,
        "weighted_precision": weighted_prec,
        "weighted_recall":   weighted_rec,
        "y_true":            y_true,
        "y_pred":            y_pred,
        "report":            report,
        "confusion_matrix":  cm,
        "n_samples":         total_samples,
    }

def model_size_mb(state_dict: dict) -> float:
    """
    Estimate model communication cost in MB.
    Counts bytes of all parameter tensors (as float32).
    """
    total_bytes = sum(
        p.numel() * p.element_size()
        for p in state_dict.values()
    )
    return total_bytes / (1024 ** 2)

def total_comm_cost_mb(
    state_dict: dict,
    n_rounds: int,
    n_clients_per_round: int,
) -> float:
    """
    Estimate total communication cost over all rounds.
    Each round: server broadcasts to C clients (download) +
                C clients upload their weights (upload).
    Cost = 2 * model_size * n_rounds * n_clients_per_round
    """
    size = model_size_mb(state_dict)
    return 2.0 * size * n_rounds * n_clients_per_round

class Timer:
    """Simple wall-clock timer context manager."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed = time.perf_counter() - self._start
        if self.name:
            log.debug("%s elapsed: %.2fs", self.name, self.elapsed)
