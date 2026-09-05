"""
server/aggregator.py — FedAvg aggregation and robust alternatives for FL-IDS.

Implements:
  1. FedAvg (McMahan et al. 2017) — weighted average by sample count.
  2. Coordinate-wise Median aggregation — Byzantine-robust alternative (Phase 5).

Design:
  - Both functions accept a list of (state_dict, n_samples) tuples and return
    a single aggregated state_dict.
  - No external FL framework; pure PyTorch tensor arithmetic.
  - All aggregation is done in float64 for numerical stability, then cast back
    to the original parameter dtype before returning.
"""
from __future__ import annotations

import copy
import logging
from typing import List, Tuple, OrderedDict

import torch

log = logging.getLogger(__name__)

ClientUpdate = Tuple[OrderedDict, int]

def fedavg(updates: List[ClientUpdate]) -> OrderedDict:
    """
    Federated Averaging aggregation (McMahan et al., 2017).

    Computes the weighted average of client model weights, where each
    client's contribution is proportional to its local dataset size:

        w_global = sum_i (n_i / N) * w_i

    Args:
        updates: List of (state_dict, n_samples) from participating clients.

    Returns:
        Aggregated global state_dict.
    """
    if not updates:
        raise ValueError("fedavg received empty updates list.")

    total_samples = sum(n for _, n in updates)
    if total_samples == 0:
        raise ValueError("Total sample count across clients is zero.")

    ref_state = updates[0][0]
    aggregated: OrderedDict = copy.deepcopy(ref_state)

    for key in aggregated:
        aggregated[key] = torch.zeros_like(
            ref_state[key], dtype=torch.float64
        )

    for state_dict, n_samples in updates:
        weight = n_samples / total_samples
        for key in aggregated:
            param = state_dict[key].to(dtype=torch.float64)
            aggregated[key] += weight * param

    for key in aggregated:
        aggregated[key] = aggregated[key].to(dtype=ref_state[key].dtype)

    log.debug(
        "FedAvg: aggregated %d client updates | total_samples=%d",
        len(updates), total_samples,
    )
    return aggregated

def coordinate_median(updates: List[ClientUpdate]) -> OrderedDict:
    """
    Coordinate-wise Median aggregation (Yin et al., 2018).

    For each parameter tensor coordinate, takes the median value across
    all client updates, ignoring sample counts (unweighted by design —
    the median is robust to a minority of Byzantine outliers).

    Tolerates up to floor((n_clients - 1) / 2) Byzantine clients.

    Args:
        updates: List of (state_dict, n_samples) from participating clients.

    Returns:
        Aggregated global state_dict (median per coordinate).
    """
    if not updates:
        raise ValueError("coordinate_median received empty updates list.")

    ref_state = updates[0][0]
    aggregated: OrderedDict = copy.deepcopy(ref_state)

    for key in aggregated:
        stacked = torch.stack(
            [sd[key].to(dtype=torch.float64) for sd, _ in updates],
            dim=0,
        )
        median_val = stacked.median(dim=0).values
        aggregated[key] = median_val.to(dtype=ref_state[key].dtype)

    log.debug(
        "Coordinate Median: aggregated %d client updates", len(updates)
    )
    return aggregated

def aggregate(
    updates: List[ClientUpdate],
    strategy: str = "fedavg",
) -> OrderedDict:
    """
    Dispatch to the requested aggregation strategy.

    Args:
        updates:  List of (state_dict, n_samples) tuples.
        strategy: One of 'fedavg' | 'median'.

    Returns:
        Aggregated global state_dict.
    """
    strategy = strategy.lower().strip()
    if strategy == "fedavg":
        return fedavg(updates)
    elif strategy in ("median", "coordinate_median"):
        return coordinate_median(updates)
    else:
        raise ValueError(
            f"Unknown aggregation strategy '{strategy}'. "
            "Choose 'fedavg' or 'median'."
        )
