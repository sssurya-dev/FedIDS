"""
attacks/byzantine.py — Byzantine attack simulation for FL-IDS.

BUG-7 / T0.9 FIX: label_flip attack is now fully implemented.

Attack types:
  1. sign_flip   — Scale-amplified gradient reversal. The malicious client
                   uploads weights that point in the OPPOSITE direction of
                   its honest update, scaled by gamma. Classic Byzantine
                   attack (Blanchard et al. 2017; Baruch et al. 2019).
                   Applied as a POST-TRAINING weight manipulation.

  2. zero        — The malicious client uploads all-zero weights, contributing
                   no gradient signal. Equivalent to a client dropout but
                   intentional.

  3. random      — The malicious client uploads Gaussian random noise instead
                   of trained weights. Magnitude controlled by noise_scale.

  4. label_flip  — DATA POISONING attack (applied BEFORE / DURING training).
                   The malicious client flips labels in its local dataset so
                   that the model it trains is corrupted at the data level.
                   For IDS: maps attack classes → BENIGN (most harmful flip).
                   This is fundamentally different from weight-space attacks:
                   it produces a seemingly legitimate weight update that is
                   poisoned at its source.

   NOTE: label_flip cannot be applied as a post-hoc weight modification.
   It requires wrapping the client's DataLoader before training begins.
   Use `make_poisoned_loader()` to create the poisoned DataLoader, then
   pass it to `train_client()` before calling `apply_byzantine_attack()`.

Usage:
    from attacks.byzantine import apply_byzantine_attack, make_poisoned_loader

    # Weight-space attacks (sign_flip, zero, random):
    poisoned_state = apply_byzantine_attack(global_state, local_state, "sign_flip")

    # Data poisoning (label_flip):
    poisoned_loader = make_poisoned_loader(original_loader, num_classes, benign_class=0)
    # Then train_client(..., dataloader=poisoned_loader)
    # No post-hoc apply_byzantine_attack() call needed.
"""
from __future__ import annotations

import copy
import logging
from typing import OrderedDict

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Post-training weight-space attacks
# ---------------------------------------------------------------------------

def apply_byzantine_attack(
    global_state: OrderedDict,
    local_state:  OrderedDict,
    attack_type:  str   = "sign_flip",
    noise_scale:  float = 10.0,
    gamma:        float = 8.0,
    client_id:    int   = 0,
) -> OrderedDict:
    """
    Apply a weight-space Byzantine attack.

    For label_flip, the attack is a DATA-LEVEL operation and must be
    applied before training via make_poisoned_loader().  Calling this
    function with attack_type='label_flip' raises ValueError.

    Args:
        global_state: Server broadcast weights (w_t).
        local_state:  Honestly trained weights (w_{t+1}^k).
        attack_type:  One of 'sign_flip' | 'zero' | 'random'.
        noise_scale:  Scale of Gaussian noise for 'random' attack.
        gamma:        Scaling factor for 'sign_flip' attack.
        client_id:    Client ID (for logging).

    Returns:
        Poisoned state_dict to submit to the server.
    """
    poisoned = copy.deepcopy(global_state)

    if attack_type == "sign_flip":
        # Δw = w_local - w_global (honest update direction)
        # Attack: submit w_global - γ·Δw  (reversed and amplified)
        flipped_keys = 0
        total_delta_norm_sq = 0.0
        for key in poisoned:
            if "num_batches_tracked" in key or "running_" in key:
                # Copy BN running stats as-is; they don't participate in the attack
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
            "Client %d [sign_flip γ=%.1f]: "
            "flipped %d tensors | ‖Δw‖₂=%.4f",
            client_id, gamma, flipped_keys, delta_norm,
        )

    elif attack_type == "zero":
        for key in poisoned:
            poisoned[key] = torch.zeros_like(global_state[key])
        log.info("Client %d [zero]: submitted all-zero weights.", client_id)

    elif attack_type == "random":
        for key in poisoned:
            poisoned[key] = (
                torch.randn_like(global_state[key].float()) * noise_scale
            ).to(dtype=global_state[key].dtype)
        log.info(
            "Client %d [random Gaussian noise σ=%.1f].", client_id, noise_scale
        )

    elif attack_type == "label_flip":
        raise ValueError(
            "attack_type='label_flip' is a DATA POISONING attack and cannot "
            "be applied as a post-hoc weight modification.\n"
            "Use make_poisoned_loader() to create a poisoned DataLoader "
            "BEFORE calling train_client(), then pass it as the dataloader "
            "argument.  No post-hoc apply_byzantine_attack() call is needed."
        )

    else:
        raise ValueError(
            f"Unknown attack_type='{attack_type}'. "
            "Choose 'sign_flip', 'zero', 'random', or 'label_flip'."
        )

    return poisoned


# ---------------------------------------------------------------------------
# T0.9 FIX: Data poisoning — label_flip
# ---------------------------------------------------------------------------

def make_poisoned_loader(
    original_loader: DataLoader,
    num_classes:     int,
    benign_label:    int   = 0,
    flip_fraction:   float = 1.0,
    seed:            int   = 42,
    client_id:       int   = 0,
) -> DataLoader:
    """
    Create a DataLoader whose labels are adversarially flipped.

    This implements a TARGETED LABEL FLIP attack for intrusion detection:
    all attack-class samples (label ≠ benign_label) are relabelled as
    BENIGN (label = benign_label).  This causes the local model to learn
    that attack traffic is normal, poisoning any downstream aggregation.

    For CIC-IDS2017 with class 0 = BENIGN:
        Any flow labelled as DDoS, PortScan, Bot, etc. → relabelled as BENIGN.

    Args:
        original_loader: The honest client's DataLoader.
        num_classes:     Total number of classes (for verification).
        benign_label:    The integer label for BENIGN/normal traffic.
                         Defaults to 0 (BENIGN is typically class 0 after
                         LabelEncoder fits sorted class names).
        flip_fraction:   Fraction of attack samples to flip (1.0 = all).
        seed:            RNG seed for deterministic partial flipping.
        client_id:       For logging.

    Returns:
        A new DataLoader with the same X but poisoned y.
    """
    # Collect all data from the original loader
    all_X: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    for X_batch, y_batch in original_loader:
        all_X.append(X_batch.cpu())
        all_y.append(y_batch.cpu())

    X = torch.cat(all_X, dim=0)
    y = torch.cat(all_y, dim=0).clone()

    # Identify attack-class samples
    attack_mask  = (y != benign_label)
    n_attacks    = int(attack_mask.sum().item())
    n_flip       = int(flip_fraction * n_attacks)

    if n_attacks == 0:
        log.warning(
            "Client %d [label_flip]: no attack samples found in partition. "
            "Attack has no effect.", client_id,
        )
        return original_loader

    # Optionally flip only a subset (for partial poisoning experiments)
    if flip_fraction < 1.0:
        rng = np.random.default_rng(seed)
        attack_indices = torch.where(attack_mask)[0].numpy()
        flip_indices   = rng.choice(attack_indices, size=n_flip, replace=False)
        y[flip_indices] = benign_label
    else:
        y[attack_mask] = benign_label

    n_total = len(y)
    n_still_attack = int((y != benign_label).sum().item())

    log.info(
        "Client %d [label_flip]: "
        "flipped %d/%d attack samples → BENIGN (label=%d). "
        "Remaining attacks: %d / %d",
        client_id, n_flip, n_attacks, benign_label, n_still_attack, n_total,
    )

    # Reconstruct DataLoader with original batch size and settings
    poisoned_ds     = TensorDataset(X, y)
    batch_size      = original_loader.batch_size or 256
    poisoned_loader = DataLoader(
        poisoned_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=original_loader.pin_memory,
    )
    return poisoned_loader


# ---------------------------------------------------------------------------
# Byzantine membership policy
# ---------------------------------------------------------------------------

def is_byzantine(client_id: int, n_byzantine: int) -> bool:
    """
    Deterministic Byzantine membership: clients 0..(n_byzantine-1) are
    malicious.  This is a simulation convention, not a security assumption.

    Args:
        client_id:   The client's index.
        n_byzantine: Number of Byzantine clients in the experiment.

    Returns:
        True if this client should behave maliciously.
    """
    return client_id < n_byzantine


def n_honest(n_clients: int, n_byzantine: int) -> int:
    """Return the number of honest clients."""
    return n_clients - n_byzantine


def check_krum_feasibility(n_clients: int, n_byzantine: int) -> bool:
    """
    Krum requires n_clients >= 2 * n_byzantine + 3.
    Returns True if the constraint is satisfied.
    """
    return n_clients >= 2 * n_byzantine + 3
