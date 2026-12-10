"""
evaluation/metrics.py — Comprehensive evaluation metrics for FL-IDS.

Computes:
  - Multi-class Accuracy, Macro F1, Weighted F1, Macro Precision, Macro Recall
  - Balanced Accuracy (crucial for severe class imbalance)
  - Matthews Correlation Coefficient (MCC)
  - False Positive Rate (FPR) and False Negative Rate (FNR):
      * Binary IDS Detection: Benign (class 0) vs. All Attacks (classes > 0)
      * Binary Detection Rate (DR / Recall of attacks)
      * Macro FPR & Macro FNR across all classes
  - Per-class metrics breakdown (Precision, Recall, F1, Support)
  - Confusion Matrix (raw and normalized)
  - Communication cost and model size metrics
"""
from __future__ import annotations

import time
import logging
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
)

log = logging.getLogger(__name__)


def compute_rates_from_cm(cm: np.ndarray, benign_class: int = 0) -> Dict[str, float]:
    """
    Compute binary (Benign vs Attack) and macro FPR / FNR from confusion matrix.

    Args:
        cm: Confusion matrix of shape (num_classes, num_classes)
        benign_class: Index representing BENIGN traffic (default 0)
    """
    num_classes = cm.shape[0]
    total_samples = np.sum(cm)
    if total_samples == 0:
        return {"binary_fpr": 0.0, "binary_fnr": 0.0, "binary_dr": 0.0, "macro_fpr": 0.0, "macro_fnr": 0.0}

    # Binary breakdown: Class benign_class = Negative (0), Any other class = Positive (1)
    tn = float(cm[benign_class, benign_class])
    fp = float(np.sum(cm[benign_class, :]) - tn)
    fn = float(np.sum(cm[:, benign_class]) - tn)
    tp = float(total_samples - tn - fp - fn)

    binary_fpr = fp / max(fp + tn, 1.0)
    binary_fnr = fn / max(fn + tp, 1.0)
    binary_dr  = tp / max(tp + fn, 1.0)  # Detection Rate / Attack Recall

    # Macro per-class FPR and FNR
    per_class_fpr = []
    per_class_fnr = []
    for c in range(num_classes):
        tp_c = cm[c, c]
        fn_c = np.sum(cm[c, :]) - tp_c
        fp_c = np.sum(cm[:, c]) - tp_c
        tn_c = total_samples - (tp_c + fn_c + fp_c)

        fpr_c = fp_c / max(fp_c + tn_c, 1.0)
        fnr_c = fn_c / max(fn_c + tp_c, 1.0)
        per_class_fpr.append(fpr_c)
        per_class_fnr.append(fnr_c)

    macro_fpr = float(np.mean(per_class_fpr))
    macro_fnr = float(np.mean(per_class_fnr))

    return {
        "binary_fpr": float(binary_fpr),
        "binary_fnr": float(binary_fnr),
        "binary_dr":  float(binary_dr),
        "macro_fpr":  macro_fpr,
        "macro_fnr":  macro_fnr,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: Optional[List[str]] = None,
    benign_class: int = 0,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a model on a DataLoader with scientific-grade cybersecurity metrics.

    Returns dict with:
        accuracy, balanced_accuracy, macro_f1, weighted_f1,
        macro_precision, macro_recall, weighted_precision, weighted_recall,
        mcc, binary_fpr, binary_fnr, binary_dr, macro_fpr, macro_fnr,
        loss, y_true, y_pred, report, confusion_matrix, per_class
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

    # Core performance metrics
    accuracy       = float(accuracy_score(y_true, y_pred))
    balanced_acc   = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1       = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1    = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec     = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec      = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_prec  = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_rec   = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    mcc            = float(matthews_corrcoef(y_true, y_pred))

    # Per-class metrics
    if class_names is not None:
        all_labels_idx = list(range(len(class_names)))
        cm = confusion_matrix(y_true, y_pred, labels=all_labels_idx)
        rates = compute_rates_from_cm(cm, benign_class=benign_class)
        per_class_p = precision_score(y_true, y_pred, labels=all_labels_idx, average=None, zero_division=0)
        per_class_r = recall_score(y_true, y_pred, labels=all_labels_idx, average=None, zero_division=0)
        per_class_f = f1_score(y_true, y_pred, labels=all_labels_idx, average=None, zero_division=0)
        present_classes = all_labels_idx
        report = classification_report(
            y_true, y_pred,
            labels=all_labels_idx,
            target_names=class_names,
            zero_division=0,
        )
    else:
        cm = confusion_matrix(y_true, y_pred)
        rates = compute_rates_from_cm(cm, benign_class=benign_class)
        present_classes = np.unique(np.concatenate([y_true, y_pred]))
        per_class_p = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_r = recall_score(y_true, y_pred, average=None, zero_division=0)
        per_class_f = f1_score(y_true, y_pred, average=None, zero_division=0)
        report = classification_report(
            y_true, y_pred,
            zero_division=0,
        )

    per_class_dict = {}
    for idx, c in enumerate(present_classes):
        name = class_names[c] if (class_names and c < len(class_names)) else f"Class_{c}"
        per_class_dict[name] = {
            "precision": float(per_class_p[idx]) if idx < len(per_class_p) else 0.0,
            "recall":    float(per_class_r[idx]) if idx < len(per_class_r) else 0.0,
            "f1":        float(per_class_f[idx]) if idx < len(per_class_f) else 0.0,
            "support":   int(np.sum(y_true == c)),
        }

    if verbose:
        log.info(
            "Acc: %.4f | Bal Acc: %.4f | Macro F1: %.4f | MCC: %.4f | Binary FPR: %.4f | Binary FNR: %.4f",
            accuracy, balanced_acc, macro_f1, mcc, rates["binary_fpr"], rates["binary_fnr"]
        )
        log.info("Classification Report:\n%s", report)

    return {
        "accuracy":           accuracy,
        "balanced_accuracy":  balanced_acc,
        "loss":               avg_loss,
        "macro_f1":           macro_f1,
        "weighted_f1":        weighted_f1,
        "macro_precision":    macro_prec,
        "macro_recall":       macro_rec,
        "weighted_precision": weighted_prec,
        "weighted_recall":    weighted_rec,
        "mcc":                mcc,
        "binary_fpr":         rates["binary_fpr"],
        "binary_fnr":         rates["binary_fnr"],
        "binary_dr":          rates["binary_dr"],
        "macro_fpr":          rates["macro_fpr"],
        "macro_fnr":          rates["macro_fnr"],
        "y_true":             y_true,
        "y_pred":             y_pred,
        "report":             report,
        "confusion_matrix":   cm,
        "per_class":          per_class_dict,
        "n_samples":          total_samples,
    }


def model_size_mb(state_dict: dict) -> float:
    """Estimate model parameter size in megabytes."""
    total_bytes = sum(p.numel() * p.element_size() for p in state_dict.values())
    return total_bytes / (1024 ** 2)


def total_comm_cost_mb(state_dict: dict, n_rounds: int, n_clients_per_round: int) -> float:
    """Theoretical communication overhead in MB: 2 * size * rounds * clients."""
    size = model_size_mb(state_dict)
    return 2.0 * size * n_rounds * n_clients_per_round


class Timer:
    """Wall-clock timer context manager."""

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
