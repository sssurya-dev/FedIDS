"""
server/aggregator.py — Aggregation strategies for FL-IDS.

Implements:
  1. FedAvg (McMahan et al., 2017) — Sample-weighted parameter averaging.
  2. Coordinate-wise Median (Yin et al., 2018) — Coordinate-wise median, unweighted.
  3. Trimmed Mean (Yin et al., 2018) — Coordinate-wise trimmed mean, removes beta extremes.
  4. Krum & Multi-Krum (Blanchard et al., 2017) — Distance-based Euclidean Byzantine resilience.

All aggregations run in float64 precision to prevent numerical drift across communication rounds.
"""
from __future__ import annotations

import copy
import logging
import math
from typing import List, Tuple, OrderedDict, Optional

import torch

log = logging.getLogger(__name__)

ClientUpdate = Tuple[OrderedDict, int]


def fedavg(updates: List[ClientUpdate]) -> OrderedDict:
    """
    Federated Averaging (McMahan et al., 2017).
    Computes w_global = sum_i (n_i / N) * w_i
    """
    if not updates:
        raise ValueError("fedavg received empty updates list.")

    total_samples = sum(n for _, n in updates)
    if total_samples == 0:
        raise ValueError("Total sample count across clients is zero.")

    ref_state = updates[0][0]
    aggregated: OrderedDict = copy.deepcopy(ref_state)

    for key in aggregated:
        aggregated[key] = torch.zeros_like(ref_state[key], dtype=torch.float64)

    for state_dict, n_samples in updates:
        weight = n_samples / total_samples
        for key in aggregated:
            param = state_dict[key].to(dtype=torch.float64)
            aggregated[key] += weight * param

    for key in aggregated:
        aggregated[key] = aggregated[key].to(dtype=ref_state[key].dtype)

    log.debug("FedAvg: aggregated %d client updates | total_samples=%d", len(updates), total_samples)
    return aggregated


def coordinate_median(updates: List[ClientUpdate]) -> OrderedDict:
    """
    Coordinate-wise Median aggregation (Yin et al., 2018).
    For each parameter tensor coordinate, computes the median across client updates.
    Tolerates up to floor((m - 1) / 2) Byzantine clients.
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

    log.debug("Coordinate Median: aggregated %d client updates", len(updates))
    return aggregated


def trimmed_mean(updates: List[ClientUpdate], beta: float = 0.2) -> OrderedDict:
    """
    Coordinate-wise Trimmed Mean (Yin et al., 2018).
    For each coordinate, removes the k smallest and k largest values, then averages
    the remaining values.

    Args:
        updates: List of (state_dict, n_samples)
        beta: Fraction of values to trim from each end (0 <= beta < 0.5).
              Default is 0.2 (20% trim per end).
    """
    if not updates:
        raise ValueError("trimmed_mean received empty updates list.")

    m = len(updates)
    k = int(math.floor(beta * m))
    if 2 * k >= m:
        k = max(0, (m - 1) // 2)

    ref_state = updates[0][0]
    aggregated: OrderedDict = copy.deepcopy(ref_state)

    for key in aggregated:
        stacked = torch.stack(
            [sd[key].to(dtype=torch.float64) for sd, _ in updates],
            dim=0,
        )
        if k > 0:
            sorted_vals, _ = torch.sort(stacked, dim=0)
            trimmed_vals = sorted_vals[k : m - k]
            mean_val = trimmed_vals.mean(dim=0)
        else:
            mean_val = stacked.mean(dim=0)

        aggregated[key] = mean_val.to(dtype=ref_state[key].dtype)

    log.debug("Trimmed Mean (beta=%.2f, k=%d): aggregated %d updates", beta, k, m)
    return aggregated


def _flatten_state_dict(state_dict: OrderedDict) -> torch.Tensor:
    """Flatten all float tensors of a state_dict into a 1D vector (float64)."""
    return torch.cat([p.flatten().to(dtype=torch.float64) for p in state_dict.values()])


def krum(updates: List[ClientUpdate], f: int = 1, multi: bool = False, multi_m: Optional[int] = None) -> OrderedDict:
    """
    Krum and Multi-Krum Byzantine-robust aggregation (Blanchard et al., 2017).

    Computes pairwise Euclidean distances between client updates.
    For each client i, calculates score s_i as sum of distances to its (m - f - 2) closest neighbors.
    - Krum: Returns update i* with lowest score.
    - Multi-Krum: Returns the average of the top multi_m updates with lowest scores.

    Args:
        updates: List of (state_dict, n_samples)
        f: Maximum number of Byzantine clients expected.
        multi: Whether to run Multi-Krum instead of single Krum.
        multi_m: Number of candidates to average in Multi-Krum (default: m - f).
    """
    if not updates:
        raise ValueError("krum received empty updates list.")

    m = len(updates)
    # Check theoretical requirement: m >= 2f + 3
    if m < 2 * f + 3:
        log.warning(
            "Krum condition m >= 2f + 3 not strictly satisfied (m=%d, f=%d, required=%d). "
            "Proceeding with available neighbors min(m-f-2, m-1).",
            m, f, 2 * f + 3
        )

    # Flatten each model into a 1D tensor
    vectors = [_flatten_state_dict(sd) for sd, _ in updates]
    matrix = torch.stack(vectors, dim=0)  # shape (m, D)

    # Compute pairwise squared Euclidean distances: ||u_i - u_j||^2
    dists = torch.cdist(matrix, matrix, p=2) ** 2  # shape (m, m)

    # Number of neighbors to sum distances over
    nb_neighbors = max(1, min(m - f - 2, m - 1))

    scores = []
    for i in range(m):
        sorted_dists, _ = torch.sort(dists[i])
        # sorted_dists[0] is distance to self (0.0), take next nb_neighbors
        score_i = torch.sum(sorted_dists[1 : nb_neighbors + 1]).item()
        scores.append(score_i)

    # Rank indices by score ascending
    ranked_indices = sorted(range(m), key=lambda idx: scores[idx])

    ref_state = updates[0][0]
    if not multi:
        best_idx = ranked_indices[0]
        log.debug("Krum selected client update %d (score=%.4e)", best_idx, scores[best_idx])
        return copy.deepcopy(updates[best_idx][0])

    # Multi-Krum: Average top multi_m models
    k_cand = multi_m if multi_m is not None else max(1, m - f)
    selected_indices = ranked_indices[:k_cand]
    log.debug("Multi-Krum selected indices: %s", selected_indices)

    aggregated: OrderedDict = copy.deepcopy(ref_state)
    for key in aggregated:
        aggregated[key] = torch.zeros_like(ref_state[key], dtype=torch.float64)

    for idx in selected_indices:
        sd = updates[idx][0]
        for key in aggregated:
            aggregated[key] += sd[key].to(dtype=torch.float64) / k_cand

    for key in aggregated:
        aggregated[key] = aggregated[key].to(dtype=ref_state[key].dtype)

    return aggregated


def aggregate(
    updates: List[ClientUpdate],
    strategy: str = "fedavg",
    byzantine_f: int = 1,
) -> OrderedDict:
    """
    Dispatch to the requested aggregation strategy.

    Args:
        updates: List of (state_dict, n_samples) tuples.
        strategy: 'fedavg' | 'median' | 'coordinate_median' | 'trimmed_mean' | 'krum' | 'multi_krum'.
        byzantine_f: Expected number of Byzantine clients (for Krum).

    Returns:
        Aggregated global state_dict.
    """
    strategy = strategy.lower().strip()
    if strategy == "fedavg":
        return fedavg(updates)
    elif strategy in ("median", "coordinate_median"):
        return coordinate_median(updates)
    elif strategy == "trimmed_mean":
        return trimmed_mean(updates, beta=0.2)
    elif strategy == "krum":
        return krum(updates, f=byzantine_f, multi=False)
    elif strategy == "multi_krum":
        return krum(updates, f=byzantine_f, multi=True)
    else:
        raise ValueError(
            f"Unknown aggregation strategy '{strategy}'. "
            "Choose 'fedavg', 'median', 'trimmed_mean', 'krum', or 'multi_krum'."
        )
