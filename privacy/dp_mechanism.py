"""
privacy/dp_mechanism.py — Differential Privacy utilities for FL-IDS.

This module provides:
  1. compute_noise_multiplier() — calibrate Gaussian noise to hit a
     target (epsilon, delta) budget using Opacus's RDP accountant.
  2. compute_epsilon() — compute the privacy budget spent after
     a given number of steps.
  3. dp_summary() — pretty-print the privacy accounting.

DP-SGD itself is applied inside client/client.py via Opacus's
PrivacyEngine. This module handles ONLY the noise calibration
and accounting utilities.

References:
  - Abadi et al. (2016), "Deep Learning with Differential Privacy"
  - Mironov (2017), "Rényi Differential Privacy"
  - Opacus RDP Accountant: https://opacus.ai
"""
from __future__ import annotations

import logging
import math
from typing import List, Tuple

log = logging.getLogger(__name__)

def compute_noise_multiplier(
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    epochs: int,
    alphas: List[float] | None = None,
    epsilon_tolerance: float = 0.01,
) -> float:
    """
    Binary search for the noise multiplier (sigma) that achieves
    (target_epsilon, target_delta)-DP using the RDP accountant.

    Args:
        target_epsilon:     Desired privacy budget epsilon.
        target_delta:       Desired failure probability delta.
        sample_rate:        Batch sampling rate = batch_size / dataset_size.
        epochs:             Number of local training epochs.
        alphas:             RDP orders to evaluate (defaults to Opacus default).
        epsilon_tolerance:  Binary search convergence tolerance on epsilon.

    Returns:
        Calibrated noise multiplier sigma >= 0.
    """
    try:
        from opacus.accountants.rdp import RDPAccountant
        from opacus.accountants.utils import get_noise_multiplier
    except ImportError:
        raise ImportError(
            "Opacus is required for DP noise calibration. "
            "Install: pip install opacus"
        )

    steps = int(math.ceil(epochs / sample_rate))

    sigma = get_noise_multiplier(
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        sample_rate=sample_rate,
        steps=steps,
        alphas=alphas,
        epsilon_tolerance=epsilon_tolerance,
    )
    log.info(
        "DP calibration: epsilon=%.2f, delta=%.1e, sample_rate=%.4f, "
        "epochs=%d -> sigma=%.4f",
        target_epsilon, target_delta, sample_rate, epochs, sigma,
    )
    return sigma

def compute_epsilon(
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    delta: float,
    alphas: List[float] | None = None,
) -> Tuple[float, float]:
    """
    Compute the privacy budget (epsilon) spent after `steps` optimiser
    steps using the RDP accountant.

    Args:
        noise_multiplier: Gaussian noise multiplier sigma.
        sample_rate:      Batch sampling rate.
        steps:            Total number of optimiser steps taken.
        delta:            Target delta for conversion from RDP to (eps, delta)-DP.
        alphas:           RDP orders.

    Returns:
        (epsilon, best_alpha): Minimum epsilon and the RDP order that achieved it.
    """
    try:
        from opacus.accountants.rdp import RDPAccountant
    except ImportError:
        raise ImportError("Opacus required. Install: pip install opacus")

    if alphas is None:
        alphas = list(range(2, 64)) + [128, 256, 512]

    accountant = RDPAccountant()
    accountant.history = [(noise_multiplier, sample_rate, steps)]
    epsilon, best_alpha = accountant.get_privacy_spent(delta=delta, alphas=alphas)

    log.info(
        "Privacy accounting: sigma=%.4f, q=%.4f, steps=%d -> "
        "epsilon=%.4f (delta=%.1e, alpha=%s)",
        noise_multiplier, sample_rate, steps, epsilon, delta, best_alpha,
    )
    return epsilon, best_alpha

def dp_summary(
    epsilon_values: List[float],
    accuracy_values: List[float],
    baseline_accuracy: float,
) -> str:
    """
    Format a privacy-utility tradeoff table.

    Args:
        epsilon_values:    List of epsilon targets tested.
        accuracy_values:   Corresponding model accuracies.
        baseline_accuracy: Non-DP accuracy (epsilon=inf).

    Returns:
        Formatted string table.
    """
    lines = [
        "\n" + "=" * 55,
        "  Privacy-Utility Tradeoff Summary",
        "  (Baseline non-DP accuracy: {:.2f}%)".format(baseline_accuracy * 100),
        "=" * 55,
        "  {:>8}  {:>12}  {:>12}".format("Epsilon", "Accuracy", "Retention"),
        "-" * 55,
    ]
    for eps, acc in zip(epsilon_values, accuracy_values):
        retention = (acc / baseline_accuracy * 100) if baseline_accuracy > 0 else 0.0
        lines.append(
            "  {:>8.1f}  {:>11.2f}%  {:>11.1f}%".format(eps, acc * 100, retention)
        )
    lines += [
        "-" * 55,
        "  {:>8}  {:>11.2f}%  {:>11.1f}%".format(
            "inf (no DP)", baseline_accuracy * 100, 100.0
        ),
        "=" * 55,
    ]
    return "\n".join(lines)
