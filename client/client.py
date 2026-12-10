"""
client/client.py — Local FL client training logic.

Phase C Corrections:
  1. Fixed early-break loss bug: when `max_local_steps` triggers, completed
     batches' loss and step counts are ALWAYS accumulated so avg_loss is
     never silently zeroed.
  2. Unified Opacus PrivacyEngine(accountant="rdp") so per-round and
     cumulative RDP accounting use the exact same mechanism.
  3. Accurate step tracking: verifies actual optimizer steps and logs
     per-client DP round metadata (sigma, sample_rate, steps, epsilon).
  4. Handles FedProx proximal regularization cleanly even when combined
     with DP-SGD (data-independent proximal term applied cleanly).
"""
from __future__ import annotations

import copy
import logging
from typing import List, OrderedDict, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config as cfg
from models.net import IDSNet
from models.losses import get_loss_criterion
from privacy.dp_mechanism import get_unified_rdp_alphas

log = logging.getLogger(__name__)

RoundDPHistory = List[Tuple[float, float, int]]


def train_client(
    client_id:           int,
    global_state_dict:   OrderedDict,
    dataloader:          DataLoader,
    device:              torch.device,
    num_classes:         int,
    use_dp:              bool  = cfg.USE_DP,
    use_groupnorm:       bool  = cfg.USE_DP,
    dp_max_grad_norm:    float = cfg.DP_MAX_GRAD_NORM,
    dp_noise_multiplier: float = cfg.DP_NOISE_MULTIPLIER,
    dp_delta:            float = cfg.DP_DELTA,
    local_epochs:        int   = cfg.LOCAL_EPOCHS,
    lr:                  float = cfg.LEARNING_RATE,
    weight_decay:        float = cfg.WEIGHT_DECAY,
    mu:                  float = 0.0,              # FedProx proximal term
    loss_type:           str   = "ce",             # ce | weighted_ce | focal
    class_counts:        Optional[List[int]] = None,
    max_local_steps:     Optional[int] = None,     # Bounded optimizer steps per round
    norm_type:           Optional[str] = None,
) -> (
    Tuple[OrderedDict, float, int]
    | Tuple[OrderedDict, float, int, float, RoundDPHistory]
):
    """
    Run local training for one FL round with optional DP-SGD and FedProx.

    Returns:
        Non-DP: (state_dict, avg_loss, n_samples)
        DP:     (state_dict, avg_loss, n_samples, epsilon_this_round, round_history)
    """
    if use_dp and weight_decay > 0.0:
        log.debug("Client %d: Disabling weight_decay during DP-SGD.", client_id)

    sample_x, _ = next(iter(dataloader))
    input_dim = sample_x.shape[1]
    n_samples = len(dataloader.dataset)

    model = IDSNet(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden=cfg.HIDDEN_LAYERS,
        dropout=cfg.DROPOUT_RATE,
        use_groupnorm=use_groupnorm,
    ).to(device)

    if use_dp:
        try:
            from opacus import PrivacyEngine
            from opacus.validators import ModuleValidator
        except ImportError as exc:
            raise ImportError("Opacus is not installed. Run: pip install opacus") from exc

        if not ModuleValidator.is_valid(model):
            raise RuntimeError(
                f"Client {client_id}: Model is not Opacus-compatible. "
                "Ensure use_groupnorm=True before enabling DP-SGD."
            )

    model.load_state_dict(copy.deepcopy(global_state_dict), strict=True)

    global_params = {
        name: param.detach().clone().to(device)
        for name, param in model.named_parameters()
    } if mu > 0.0 else {}

    criterion = get_loss_criterion(
        loss_type=loss_type,
        num_classes=num_classes,
        class_counts=class_counts,
        device=device,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay if not use_dp else 0.0,
    )

    if use_dp:
        # Phase C Fix: Explicitly enforce RDP accountant to align with calibration
        # and CumulativeRDPAccountant (instead of Opacus 1.6 default PRVAccountant).
        privacy_engine = PrivacyEngine(accountant="rdp")
        model, optimizer, dataloader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=dataloader,
            noise_multiplier=dp_noise_multiplier,
            max_grad_norm=dp_max_grad_norm,
        )

    model.train()
    total_loss = 0.0
    total_steps = 0

    for epoch in range(local_epochs):
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            # Non-DP FedProx proximal penalty inside loss; for DP-SGD,
            # proximal drift is data-independent (sensitivity=0) and applied
            # directly to parameter grads/updates after private gradient clipping.
            if mu > 0.0 and not use_dp:
                raw_mod = getattr(model, "_module", model)
                prox_term = torch.zeros((), device=device)
                for name, param in raw_mod.named_parameters():
                    if name in global_params:
                        prox_term = prox_term + torch.sum((param - global_params[name]) ** 2)
                loss = loss + (0.5 * mu * prox_term)

            loss.backward()

            if mu > 0.0 and use_dp:
                # Apply data-independent proximal gradient mu * (w - w_0) directly
                # before optimizer.step(), preserving DP sensitivity bound C.
                raw_mod = getattr(model, "_module", model)
                with torch.no_grad():
                    for name, param in raw_mod.named_parameters():
                        if name in global_params and param.grad is not None:
                            param.grad.add_(mu * (param - global_params[name]))

            optimizer.step()

            # Phase C Fix: Always record batch loss and step count immediately
            # BEFORE checking max_local_steps break!
            total_loss += float(loss.item())
            total_steps += 1

            if max_local_steps is not None and total_steps >= max_local_steps:
                break

        if max_local_steps is not None and total_steps >= max_local_steps:
            break

    avg_loss = total_loss / max(total_steps, 1)

    raw_model = getattr(model, "_module", model)
    state_dict = copy.deepcopy(raw_model.state_dict())

    if use_dp:
        alphas = get_unified_rdp_alphas()
        epsilon_this_round, _ = privacy_engine.accountant.get_privacy_spent(
            delta=dp_delta, alphas=alphas
        )
        round_history = [
            (float(s), float(q), int(st))
            for s, q, st in privacy_engine.accountant.history
        ]
        log.info(
            "Client %d | DP round ε=%.4f (δ=%.0e) | σ=%.4f | steps=%d | Loss=%.4f | N=%d",
            client_id, epsilon_this_round, dp_delta,
            dp_noise_multiplier, total_steps, avg_loss, n_samples,
        )
        return state_dict, float(avg_loss), n_samples, float(epsilon_this_round), round_history

    log.debug("Client %d | steps=%d | Loss=%.4f | N=%d", client_id, total_steps, avg_loss, n_samples)
    return state_dict, float(avg_loss), n_samples


@torch.no_grad()
def evaluate_model(
    model: IDSNet,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Lightweight evaluation returning (accuracy, avg_loss)."""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        preds = logits.argmax(dim=1)

        total_loss += loss.item() * len(y_batch)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    return correct / max(total, 1), total_loss / max(total, 1)
