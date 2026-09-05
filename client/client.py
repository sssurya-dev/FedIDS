"""
client/client.py — Local FL client training logic.

Each FL client:
  1. Receives the global model state_dict from the server.
  2. Copies it into a local model instance.
  3. Runs E epochs of SGD (or DP-SGD via Opacus) on its local DataLoader.
  4. Returns (updated_state_dict, avg_training_loss, n_samples).

The client is stateless between rounds — it does NOT persist model state.
All state lives on the server (global model weights).

DP-SGD path (USE_DP=True):
  - Wraps the optimizer with Opacus PrivacyEngine.
  - Uses per-sample gradient clipping (max_grad_norm) + Gaussian noise.
  - Tracks spent privacy budget via RDP accountant.
  - Returns epsilon alongside the normal tuple when DP is enabled.
"""
from __future__ import annotations

import copy
import logging
from typing import OrderedDict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config as cfg
from models.net import IDSNet

log = logging.getLogger(__name__)

def train_client(
    client_id: int,
    global_state_dict: OrderedDict,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    use_dp: bool = cfg.USE_DP,
    dp_max_grad_norm: float = cfg.DP_MAX_GRAD_NORM,
    dp_noise_multiplier: float = cfg.DP_NOISE_MULTIPLIER,
    dp_delta: float = cfg.DP_DELTA,
    local_epochs: int = cfg.LOCAL_EPOCHS,
    lr: float = cfg.LEARNING_RATE,
    weight_decay: float = cfg.WEIGHT_DECAY,
) -> Tuple[OrderedDict, float, int] | Tuple[OrderedDict, float, int, float]:
    """
    Run local training for one FL round.

    Args:
        client_id:          Client index (for logging).
        global_state_dict:  Weights broadcast from the server.
        dataloader:         Local training DataLoader.
        device:             torch.device ('cuda' or 'cpu').
        num_classes:        Number of output classes.
        use_dp:             Whether to apply Opacus DP-SGD.
        dp_max_grad_norm:   L2 norm clip threshold for per-sample gradients.
        dp_noise_multiplier:Gaussian noise multiplier (σ).
        dp_delta:           Target δ for (ε, δ)-DP accounting.
        local_epochs:       Number of local SGD passes.
        lr:                 Learning rate.
        weight_decay:       L2 regularisation coefficient.

    Returns:
        Without DP: (state_dict, avg_loss, n_samples)
        With    DP: (state_dict, avg_loss, n_samples, epsilon_spent)
    """
    sample_x, _ = next(iter(dataloader))
    input_dim = sample_x.shape[1]
    n_samples = len(dataloader.dataset)

    model = IDSNet(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden=cfg.HIDDEN_LAYERS,
        dropout=cfg.DROPOUT_RATE,
    ).to(device)

    epsilon_spent: float | None = None
    if use_dp:
        try:
            from opacus import PrivacyEngine
            from opacus.validators import ModuleValidator
        except ImportError as exc:
            raise ImportError(
                "Opacus is not installed. Run: pip install opacus"
            ) from exc

        if not ModuleValidator.is_valid(model):
            model = ModuleValidator.fix(model).to(device)

    model.load_state_dict(copy.deepcopy(global_state_dict), strict=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    if use_dp:
        privacy_engine = PrivacyEngine()
        model, optimizer, dataloader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=dataloader,
            noise_multiplier=dp_noise_multiplier,
            max_grad_norm=dp_max_grad_norm,
        )

    model.train()
    total_loss = 0.0
    total_batches = 0

    for epoch in range(local_epochs):
        epoch_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        log.debug("  Client %d | Epoch %d/%d | Loss: %.4f",
                  client_id, epoch + 1, local_epochs, avg_epoch_loss)
        total_loss += avg_epoch_loss
        total_batches += 1

    avg_loss = total_loss / max(total_batches, 1)

    if use_dp:
        epsilon_spent = privacy_engine.get_epsilon(delta=dp_delta)
        log.info(
            "Client %d | DP budget: ε=%.4f (δ=%.0e) | Loss: %.4f | N: %d",
            client_id, epsilon_spent, dp_delta, avg_loss, n_samples,
        )

    raw_model = getattr(model, "_module", model)
    state_dict = copy.deepcopy(raw_model.state_dict())

    if use_dp and epsilon_spent is not None:
        return state_dict, avg_loss, n_samples, epsilon_spent
    return state_dict, avg_loss, n_samples

@torch.no_grad()
def evaluate_model(
    model: IDSNet,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate model on a DataLoader.

    Returns:
        (accuracy, avg_loss) as floats.
    """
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

    accuracy = correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return accuracy, avg_loss
