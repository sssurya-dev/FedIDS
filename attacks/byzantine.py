"""
attacks/byzantine.py — Byzantine attack simulation for FL-IDS.

Implements M malicious clients that corrupt their model updates
to degrade global model performance.

Attack types:
  1. sign_flip  — Negate (sign-flip) all gradient values in the
                  weight update delta. Classic Byzantine attack.
  2. zero       — Return all-zero weights (null update).
  3. random     — Return Gaussian noise weights (large scale).
  4. label_flip — (data poisoning) flip labels during training;
                  the weight update is computed on poisoned labels.

Usage:
    from attacks.byzantine import apply_byzantine_attack
    poisoned_state = apply_byzantine_attack(global_state, local_state, "sign_flip")
"""
from __future__ import annotations

import copy
import logging
from typing import OrderedDict

import torch

log = logging.getLogger(__name__)

def apply_byzantine_attack(
    global_state: OrderedDict,
    local_state: OrderedDict,
    attack_type: str = "sign_flip",
    noise_scale: float = 10.0,
    gamma: float = 8.0,
    client_id: int = 0,
) -> OrderedDict:
    poisoned = copy.deepcopy(global_state)

    if attack_type == "sign_flip":
        flipped_keys = 0
        total_delta_norm_sq = 0.0
        for key in poisoned:
            if "num_batches_tracked" in key or "running_" in key:
                poisoned[key] = copy.deepcopy(local_state[key])
                continue
            delta = local_state[key].float() - global_state[key].float()
            total_delta_norm_sq += float(torch.sum(delta ** 2))
            poisoned[key] = (global_state[key].float() - gamma * delta).to(
                dtype=global_state[key].dtype
            )
            flipped_keys += 1
        delta_norm = total_delta_norm_sq ** 0.5
        log.info(
            "Client %d [Byzantine sign_flip]: flipped %d weight tensors with gamma=%.1f | ||delta||_2=%.4f",
            client_id, flipped_keys, gamma, delta_norm
        )

    elif attack_type == "zero":
        for key in poisoned:
            poisoned[key] = torch.zeros_like(global_state[key])
        log.info("Client %d [Byzantine zero]: uploaded zero weights.", client_id)

    elif attack_type == "random":
        for key in poisoned:
            poisoned[key] = (
                torch.randn_like(global_state[key].float()) * noise_scale
            ).to(dtype=global_state[key].dtype)
        log.info("Client %d [Byzantine random]: uploaded Gaussian noise (scale=%.1f).", client_id, noise_scale)

    else:
        raise ValueError(
            f"Unknown attack_type='{attack_type}'. "
            "Choose 'sign_flip', 'zero', or 'random'."
        )

    return poisoned

def is_byzantine(client_id: int, n_byzantine: int) -> bool:
    """
    Simple policy: the first n_byzantine clients are malicious.
    Client IDs 0..(n_byzantine-1) are Byzantine.

    Args:
        client_id:   The client's ID.
        n_byzantine: Number of Byzantine clients (M in config).

    Returns:
        True if this client should submit a poisoned update.
    """
    return client_id < n_byzantine
