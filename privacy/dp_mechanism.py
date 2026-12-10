"""
privacy/dp_mechanism.py — Differential Privacy utilities for FL-IDS.

Phase C Corrections:
  1. Consistent RDP accounting: uses unified RDP alphas matching Opacus
     RDPAccountant.DEFAULT_ALPHAS extended with high orders [128, 256, 512]
     across both noise calibration and cumulative privacy accounting.
  2. Per-client noise calibration & worst-case verification: under Non-IID
     Dirichlet partitioning, client dataset sizes N_k differ substantially
     (e.g., 46,724 vs 443,136 flows), producing different Poisson subsampling
     rates q_k = 1 / ceil(N_k / B). Calibrating sigma to average N_k causes
     smaller clients to overshoot target_epsilon. We provide both:
       - calibrate_client_noise_multipliers(): exact per-client sigma_k for
         (q_k, T_k), yielding tight utility while guaranteeing eps_k <= eps_target
         for every client under parallel composition.
       - calibrate_uniform_noise_multiplier(): single worst-case sigma
         calibrated to max_k(q_k) and max_k(T_k).
  3. Zero heuristic fallbacks: failures raise explicitly.
  4. Strict Record-Level DP scope: Opacus DP-SGD protects individual flow/packet
     records within disjoint client datasets D_0, ..., D_{K-1}. Under parallel
     composition over disjoint datasets, overall record-level epsilon is
     max_k epsilon_k(delta). Client-level DP is NOT claimed.

References:
  - Abadi et al. (2016), "Deep Learning with Differential Privacy", ACM CCS
  - Mironov (2017), "Rényi Differential Privacy", IEEE CSF
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


def get_unified_rdp_alphas() -> List[float]:
    """
    Return unified RDP orders combining Opacus RDPAccountant.DEFAULT_ALPHAS
    (fractional orders 1.1..10.9 and integers 12..63) with high orders
    [128, 256, 512] so calibration and accounting share identical grids.
    """
    try:
        from opacus.accountants.rdp import RDPAccountant
        base = list(RDPAccountant.DEFAULT_ALPHAS)
    except ImportError:
        base = [1.1 + 0.1 * i for i in range(99)] + list(range(12, 64))
    extra = [128.0, 256.0, 512.0]
    return sorted({float(a) for a in base + extra})


def compute_noise_multiplier(
    target_epsilon:     float,
    target_delta:       float,
    sample_rate:        float,
    steps:              int,
    alphas:             Optional[List[float]] = None,
    epsilon_tolerance:  float = 0.005,
) -> float:
    """
    Binary-search for noise multiplier (sigma) achieving
    (target_epsilon, target_delta)-DP under RDP accounting.

    Never uses heuristic fallbacks.
    """
    try:
        from opacus.accountants.utils import get_noise_multiplier
    except ImportError as exc:
        raise ImportError(
            "Opacus is required for DP noise calibration. "
            "Install: pip install opacus>=1.4.0"
        ) from exc

    if target_epsilon <= 0:
        raise ValueError(f"target_epsilon must be > 0, got {target_epsilon}")
    if not (0 < sample_rate <= 1.0):
        raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate}")
    if steps <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")

    if alphas is None:
        alphas = get_unified_rdp_alphas()

    sigma = float(get_noise_multiplier(
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        sample_rate=sample_rate,
        steps=steps,
        accountant="rdp",
        alphas=alphas,
        epsilon_tolerance=epsilon_tolerance,
    ))

    # Verify calibration closure immediately
    achieved, best_alpha = compute_epsilon(
        noise_multiplier=sigma,
        sample_rate=sample_rate,
        steps=steps,
        delta=target_delta,
        alphas=alphas,
    )
    if achieved > target_epsilon + 1e-4:
        raise RuntimeError(
            f"Noise calibration closure failed: target={target_epsilon}, "
            f"achieved={achieved} for sigma={sigma}, q={sample_rate}, steps={steps}"
        )

    log.info(
        "DP calibration [RDP]: target_ε=%.3f, achieved_ε=%.4f, δ=%.1e, "
        "q=%.6f, steps=%d → σ=%.4f (α=%.1f)",
        target_epsilon, achieved, target_delta, sample_rate, steps, sigma, best_alpha,
    )
    return sigma


def compute_epsilon(
    noise_multiplier: float,
    sample_rate:      float,
    steps:            int,
    delta:            float,
    alphas:           Optional[List[float]] = None,
) -> Tuple[float, float]:
    """Compute (epsilon, best_alpha) under RDP for a single (sigma, q, steps) tuple."""
    return compute_epsilon_from_history(
        history=[(float(noise_multiplier), float(sample_rate), int(steps))],
        delta=delta,
        alphas=alphas,
    )


def compute_epsilon_from_history(
    history: List[Tuple[float, float, int]],
    delta:   float,
    alphas:  Optional[List[float]] = None,
) -> Tuple[float, float]:
    """
    Compute true cumulative (epsilon, best_alpha) from accumulated RDP history
    tuples (sigma, sample_rate, num_steps).
    """
    if not history:
        raise ValueError("compute_epsilon_from_history: history is empty.")

    try:
        from opacus.accountants.rdp import RDPAccountant
    except ImportError as exc:
        raise ImportError("Opacus required. Install: pip install opacus") from exc

    if alphas is None:
        alphas = get_unified_rdp_alphas()

    accountant = RDPAccountant()
    accountant.history = [(float(s), float(q), int(st)) for s, q, st in history]
    epsilon, best_alpha = accountant.get_privacy_spent(delta=delta, alphas=alphas)

    return float(epsilon), float(best_alpha)


class CumulativeRDPAccountant:
    """
    Maintains cumulative RDP history per client across all FL communication rounds.
    """

    def __init__(self, alphas: Optional[List[float]] = None) -> None:
        self._history: List[Tuple[float, float, int]] = []
        self._alphas: List[float] = alphas if alphas is not None else get_unified_rdp_alphas()

    def accumulate(self, round_history: List[Tuple[float, float, int]]) -> None:
        """Append one round's (sigma, q, steps) entries to this client's log."""
        self._history.extend((float(s), float(q), int(st)) for s, q, st in round_history)

    def get_epsilon(
        self,
        delta:  float,
        alphas: Optional[List[float]] = None,
    ) -> Tuple[float, float]:
        """Return (cumulative_epsilon, best_alpha) across all rounds for this client."""
        use_alphas = alphas if alphas is not None else self._alphas
        return compute_epsilon_from_history(self._history, delta, use_alphas)

    @property
    def history(self) -> List[Tuple[float, float, int]]:
        return list(self._history)

    @property
    def total_steps(self) -> int:
        return sum(steps for _, _, steps in self._history)

    @property
    def n_rounds(self) -> int:
        return len(self._history)

    def reset(self) -> None:
        self._history = []

    def __repr__(self) -> str:
        return (
            f"CumulativeRDPAccountant("
            f"entries={len(self._history)}, total_steps={self.total_steps})"
        )


def opacus_actual_sample_rate(n_samples: int, batch_size: int) -> float:
    """
    Exact Poisson sample rate used internally by Opacus make_private():
    Opacus DPDataLoader sets sample_rate = 1 / len(DataLoader(drop_last=False)).
    """
    n_batches = max(1, math.ceil(n_samples / batch_size))
    return 1.0 / float(n_batches)


def calibrate_client_noise_multipliers(
    client_sizes:          Dict[int, int],
    batch_size:            int,
    local_epochs:          int,
    participation_counts:  Dict[int, int],
    target_epsilon:        float,
    target_delta:          float,
    max_local_steps:       Optional[int] = None,
    epsilon_tolerance:     float = 0.005,
) -> Dict[int, Dict[str, float]]:
    """
    Calibrate per-client noise multipliers sigma_k so EVERY client satisfies
    achieved_epsilon_k <= target_epsilon across its exact total step budget.

    Why this is necessary:
      Under Non-IID Dirichlet partitioning, client dataset sizes N_k differ
      widely, so actual Poisson subsampling rate q_k = 1 / ceil(N_k / B) differs
      per client. Client participation schedules (determined solely by seed and
      client IDs, independent of training records) define T_k = steps_per_round_k
      * participation_counts[k]. Calibrating sigma_k per client guarantees via
      parallel composition across disjoint client partitions that:
          max_k epsilon_k(delta) <= target_epsilon.

    Returns:
      dict[cid -> {
          "sigma": float,
          "sample_rate": float,
          "steps_per_round": int,
          "total_steps": int,
          "predicted_epsilon": float,
      }]
    """
    alphas = get_unified_rdp_alphas()
    calibration: Dict[int, Dict[str, float]] = {}

    for cid, n_samples in client_sizes.items():
        n_batches = max(1, math.ceil(n_samples / batch_size))
        q_k = 1.0 / float(n_batches)

        unbounded_steps = local_epochs * n_batches
        steps_per_round = (
            min(max_local_steps, unbounded_steps)
            if max_local_steps is not None
            else unbounded_steps
        )
        rounds_k = participation_counts.get(cid, 0)
        total_steps_k = int(steps_per_round * rounds_k)

        if total_steps_k == 0:
            calibration[cid] = {
                "sigma": 0.0,
                "sample_rate": q_k,
                "steps_per_round": int(steps_per_round),
                "total_steps": 0,
                "predicted_epsilon": 0.0,
            }
            continue

        sigma_k = compute_noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            sample_rate=q_k,
            steps=total_steps_k,
            alphas=alphas,
            epsilon_tolerance=epsilon_tolerance,
        )
        pred_eps, _ = compute_epsilon(
            noise_multiplier=sigma_k,
            sample_rate=q_k,
            steps=total_steps_k,
            delta=target_delta,
            alphas=alphas,
        )
        calibration[cid] = {
            "sigma": float(sigma_k),
            "sample_rate": float(q_k),
            "steps_per_round": int(steps_per_round),
            "total_steps": int(total_steps_k),
            "predicted_epsilon": float(pred_eps),
        }

    return calibration


def calibrate_uniform_noise_multiplier(
    client_sizes:         Dict[int, int],
    batch_size:           int,
    local_epochs:         int,
    participation_counts: Dict[int, int],
    target_epsilon:       float,
    target_delta:         float,
    max_local_steps:      Optional[int] = None,
    epsilon_tolerance:    float = 0.005,
) -> Tuple[float, float, int]:
    """
    Calibrate a SINGLE uniform noise multiplier sigma guaranteed to bound ALL
    clients below target_epsilon by using worst-case (q_max, total_steps_max).
    Returns (sigma, q_max, total_steps_max).
    """
    q_max = max(opacus_actual_sample_rate(n, batch_size) for n in client_sizes.values())
    max_steps = 0
    for cid, n_samples in client_sizes.items():
        n_batches = max(1, math.ceil(n_samples / batch_size))
        unbounded = local_epochs * n_batches
        spr = min(max_local_steps, unbounded) if max_local_steps is not None else unbounded
        max_steps = max(max_steps, spr * participation_counts.get(cid, 0))

    sigma = compute_noise_multiplier(
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        sample_rate=q_max,
        steps=max_steps,
        epsilon_tolerance=epsilon_tolerance,
    )
    return sigma, q_max, max_steps


def dp_summary(
    epsilon_targets:   List[float],
    achieved_epsilons: List[float],
    accuracy_values:   List[float],
    macro_f1_values:   List[float],
    baseline_accuracy: float,
    baseline_f1:       float,
) -> str:
    """Format a privacy-utility tradeoff table distinguishing target vs achieved epsilon."""
    hdr = f"\n{'='*84}\n  Privacy-Utility Tradeoff (Record-Level DP — Opacus DP-SGD, RDP)\n"
    hdr += f"  Baseline non-DP: Accuracy={baseline_accuracy*100:.2f}%  Macro F1={baseline_f1:.4f}\n"
    hdr += "=" * 84
    sep = "-" * 84
    col = f"  {'Target ε':>9}  {'Achieved ε':>10}  {'Accuracy':>10}  {'Acc Ret':>8}  {'Macro F1':>10}  {'F1 Ret':>8}"

    rows = [hdr, col, sep]
    for tgt, ach, acc, f1 in zip(epsilon_targets, achieved_epsilons, accuracy_values, macro_f1_values):
        acc_ret = (acc / baseline_accuracy * 100) if baseline_accuracy > 0 else 0.0
        f1_ret  = (f1  / baseline_f1        * 100) if baseline_f1       > 0 else 0.0
        rows.append(
            f"  {tgt:>9.2f}  {ach:>10.4f}  {acc*100:>9.2f}%  {acc_ret:>7.1f}%"
            f"  {f1:>10.4f}  {f1_ret:>7.1f}%"
        )
    rows += [
        sep,
        f"  {'∞ (no DP)':>9}  {'∞':>10}  {baseline_accuracy*100:>9.2f}%  {'100.0':>7}%"
        f"  {baseline_f1:>10.4f}  {'100.0':>7}%",
        "=" * 84,
    ]
    return "\n".join(rows)
