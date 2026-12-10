"""
run_phase4_dp.py — Phase 4 / Phase C: Differential Privacy Evaluation Sweep.

Phase C Corrections:
  1. Per-client noise multiplier calibration accounting for exact per-client
     sample rates q_k = 1 / ceil(N_k / B) and exact participation schedule T_k.
     Guarantees every client satisfies achieved_epsilon_k <= target_epsilon.
  2. Unified RDP accounting (`PrivacyEngine(accountant="rdp")` + unified alphas).
  3. Zero `train_loss=0.0000` bug (fixed in `client/client.py`).
  4. Strict budget assertion: verifies `achieved_epsilon <= target_epsilon + tol`.
  5. Complete logging:
     - Round-by-round metrics -> `benchmark/logs/dp_sweep.csv`
     - Final summary metrics (incl. test set & per-class F1) -> `benchmark/logs/dp_sweep_summary.csv`
  6. Evaluates best validation checkpoint on `test_global.npz` once per epsilon.

Privacy Scope Disclosure:
  Opacus DP-SGD with per-sample clipping provides RECORD-LEVEL (sample-level)
  differential privacy over disjoint client flow/packet partitions. Under
  parallel composition across disjoint client datasets, the overall record-level
  privacy guarantee is max_k epsilon_k(delta). Client-level DP is NOT claimed.

Usage:
    python run_phase4_dp.py
"""
from __future__ import annotations

import copy
import csv
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from data_loader import (
    load_client_dataloader,
    load_val_dataloader,
    load_global_test_dataloader,
    get_num_features,
    get_num_classes,
)
from models.net import build_model
from client.client import train_client
from server.aggregator import aggregate
from evaluation.metrics import evaluate
from privacy.dp_mechanism import (
    calibrate_client_noise_multipliers,
    CumulativeRDPAccountant,
    dp_summary,
    get_unified_rdp_alphas,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Canonical DP sweep protocol
DP_ROUNDS       = 5
DP_LOCAL_EPOCHS = 1
DP_LOCAL_STEPS  = 50
DP_BATCH_SIZE   = cfg.LOCAL_BATCH_SIZE     # 1024
DP_EPSILONS     = cfg.DP_EPSILON_SWEEP     # [0.5, 1.0, 2.0, 5.0, 10.0]
DP_DELTA        = cfg.DP_DELTA             # 1e-5
DP_CLIP_NORM    = cfg.DP_MAX_GRAD_NORM     # 1.0
DP_FRACTION     = cfg.CLIENT_FRACTION      # 0.8 (4 clients per round)

CLASS_NAMES = [
    "BENIGN", "Bot", "Brute Force", "DDoS", "DoS",
    "Heartbleed", "Infiltration", "PortScan", "Web Attack",
]


def plot_privacy_utility(
    target_epsilons:   List[float],
    achieved_epsilons: List[float],
    val_accuracies:    List[float],
    val_f1_scores:     List[float],
    test_accuracies:   List[float],
    test_f1_scores:    List[float],
    baseline_acc:      float,
    baseline_f1:       float,
    save_path:         Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available. Skipping plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    x_pos = np.arange(len(target_epsilons))
    x_labels = [
        f"tgt={t:.1f}\n(ach={a:.2f})"
        for t, a in zip(target_epsilons, achieved_epsilons)
    ]

    # Subplot 1: Accuracy
    if baseline_acc > 0:
        ax1.axhline(baseline_acc * 100, color="green", linestyle="--", linewidth=2,
                    label=f"Non-DP Baseline ({baseline_acc*100:.2f}%)")
    ax1.plot(x_pos, [a * 100 for a in test_accuracies], marker="o", color="#2980b9",
             linewidth=2.5, markersize=8, label="DP-SGD Test Accuracy")
    ax1.plot(x_pos, [a * 100 for a in val_accuracies], marker="^", color="#5dade2",
             linestyle=":", linewidth=1.8, markersize=6, label="DP-SGD Val Accuracy")

    for i, a in enumerate([x * 100 for x in test_accuracies]):
        ret = (a / (baseline_acc * 100)) * 100 if baseline_acc > 0 else 0
        ax1.annotate(f"{a:.2f}%\n({ret:.1f}%)", (i, a),
                     textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=8, fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, fontsize=9)
    ax1.set_xlabel("Record-Level Privacy Budget (Target vs Achieved ε, δ=1e-5)",
                   fontsize=10, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("DP-SGD Accuracy vs Privacy Budget", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.legend(fontsize=9, loc="lower right")
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Macro F1
    if baseline_f1 > 0:
        ax2.axhline(baseline_f1, color="green", linestyle="--", linewidth=2,
                    label=f"Non-DP Baseline (F1={baseline_f1:.4f})")
    ax2.plot(x_pos, test_f1_scores, marker="s", color="#e67e22",
             linewidth=2.5, markersize=8, label="DP-SGD Test Macro F1")
    ax2.plot(x_pos, val_f1_scores, marker="d", color="#f5b041",
             linestyle=":", linewidth=1.8, markersize=6, label="DP-SGD Val Macro F1")

    for i, f in enumerate(test_f1_scores):
        ret_f1 = (f / baseline_f1) * 100 if baseline_f1 > 0 else 0
        ax2.annotate(f"{f:.4f}\n({ret_f1:.1f}%)", (i, f),
                     textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=8, fontweight="bold")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, fontsize=9)
    ax2.set_xlabel("Record-Level Privacy Budget (Target vs Achieved ε, δ=1e-5)",
                   fontsize=10, fontweight="bold")
    ax2.set_ylabel("Macro F1-Score", fontsize=11, fontweight="bold")
    ax2.set_title("DP-SGD Macro F1 vs Privacy Budget", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 1.08)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "FL-IDS Differential Privacy Tradeoff (Verified Cumulative RDP, Record-Level)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Privacy-utility plot saved → %s", save_path)


def run_dp_sweep() -> None:
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.RANDOM_SEED)
        log.info("GPU: %s", torch.cuda.get_device_name(0))

    input_dim   = get_num_features()
    num_classes = get_num_classes()

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=DP_BATCH_SIZE)
        for cid in range(cfg.NUM_CLIENTS)
    }
    val_loader  = load_val_dataloader(batch_size=1024)
    test_loader = load_global_test_dataloader(batch_size=1024)

    # Non-DP baseline reference (validation + test)
    ckpt_path = cfg.CHECKPOINTS_DIR / "fl_run_best.pt"
    baseline_val_acc, baseline_val_f1 = 0.0, 0.0
    baseline_test_acc, baseline_test_f1 = 0.0, 0.0
    if ckpt_path.exists():
        ckpt   = torch.load(ckpt_path, map_location=device, weights_only=True)
        m_base = build_model(input_dim, num_classes, use_groupnorm=False).to(device)
        m_base.load_state_dict(ckpt["state_dict"], strict=True)
        bm_val  = evaluate(m_base, val_loader, device, verbose=False)
        bm_test = evaluate(m_base, test_loader, device, verbose=False)
        baseline_val_acc, baseline_val_f1   = float(bm_val["accuracy"]),  float(bm_val["macro_f1"])
        baseline_test_acc, baseline_test_f1 = float(bm_test["accuracy"]), float(bm_test["macro_f1"])
        log.info(
            "Non-DP baseline: Val Acc=%.2f%% F1=%.4f | Test Acc=%.2f%% F1=%.4f",
            baseline_val_acc * 100, baseline_val_f1,
            baseline_test_acc * 100, baseline_test_f1,
        )

    client_sizes = {cid: len(client_loaders[cid].dataset) for cid in range(cfg.NUM_CLIENTS)}
    n_select     = max(1, math.ceil(DP_FRACTION * cfg.NUM_CLIENTS))
    alphas       = get_unified_rdp_alphas()

    # Pre-generate deterministic, data-independent client participation schedule
    # so per-client noise calibration matches exact participation counts.
    sched_rng = random.Random(cfg.RANDOM_SEED)
    round_schedule = [
        sched_rng.sample(range(cfg.NUM_CLIENTS), k=n_select)
        for _ in range(DP_ROUNDS)
    ]
    participation_counts = {
        cid: sum(1 for s in round_schedule if cid in s)
        for cid in range(cfg.NUM_CLIENTS)
    }
    log.info("Client sizes: %s", client_sizes)
    log.info("Schedule (%d rounds): %s", DP_ROUNDS, round_schedule)
    log.info("Participation counts: %s", participation_counts)

    # Round-by-round log CSV
    log_path = cfg.BENCHMARK_LOGS_DIR / "dp_sweep.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    round_csv = open(log_path, "w", newline="")
    round_writer = csv.DictWriter(round_csv, fieldnames=[
        "epsilon_target", "round", "rounds_total",
        "train_loss", "val_accuracy", "val_macro_f1",
        "epsilon_achieved_max", "epsilon_achieved_mean",
        "delta", "sigma_min", "sigma_max", "clip_norm",
        "sample_rate_min", "sample_rate_max",
        "round_steps_sum", "cumulative_steps_sum",
    ])
    round_writer.writeheader()

    # Summary CSV (with test set and per-class F1)
    summary_path = cfg.BENCHMARK_LOGS_DIR / "dp_sweep_summary.csv"
    summary_csv = open(summary_path, "w", newline="")
    per_class_cols = [f"f1_{c.replace(' ', '_')}" for c in CLASS_NAMES]
    summary_writer = csv.DictWriter(summary_csv, fieldnames=[
        "epsilon_target", "epsilon_achieved", "delta",
        "sigma_min", "sigma_max", "sigma_mean", "clip_norm",
        "sample_rate_min", "sample_rate_max", "total_optimizer_steps",
        "communication_rounds", "final_train_loss",
        "val_accuracy", "val_macro_f1",
        "test_accuracy", "test_macro_f1", "test_weighted_f1",
        "test_balanced_accuracy", "test_mcc",
        "test_binary_fpr", "test_binary_fnr", "test_binary_dr",
        "training_time_s",
    ] + per_class_cols)
    summary_writer.writeheader()

    t_eps_list, a_eps_list = [], []
    val_acc_list, val_f1_list = [], []
    test_acc_list, test_f1_list = [], []

    for eps_target in DP_EPSILONS:
        log.info(
            "\n%s\n  DP Sweep: target ε = %.2f (record-level, δ=%.1e)\n%s",
            "=" * 65, eps_target, DP_DELTA, "=" * 65,
        )

        random.seed(cfg.RANDOM_SEED)
        np.random.seed(cfg.RANDOM_SEED)
        torch.manual_seed(cfg.RANDOM_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.RANDOM_SEED)

        # Calibrate per-client sigma_k using each client's actual q_k and T_k
        client_cal = calibrate_client_noise_multipliers(
            client_sizes=client_sizes,
            batch_size=DP_BATCH_SIZE,
            local_epochs=DP_LOCAL_EPOCHS,
            participation_counts=participation_counts,
            target_epsilon=eps_target,
            target_delta=DP_DELTA,
            max_local_steps=DP_LOCAL_STEPS,
            epsilon_tolerance=0.005,
        )
        for cid, info in client_cal.items():
            log.info(
                "  Calibrated Client %d: N=%6d | q=%.5f | steps=%3d | σ=%.4f | pred_ε=%.4f",
                cid, client_sizes[cid], info["sample_rate"],
                info["total_steps"], info["sigma"], info["predicted_epsilon"],
            )

        global_model = build_model(input_dim, num_classes, use_groupnorm=True).to(device)
        global_state = copy.deepcopy(global_model.state_dict())

        dp_accountants = {
            cid: CumulativeRDPAccountant(alphas=alphas)
            for cid in range(cfg.NUM_CLIENTS)
        }

        best_val_f1 = -1.0
        best_state = copy.deepcopy(global_state)
        t_start = time.perf_counter()
        final_val_m = None
        last_avg_loss = 0.0

        active_sigmas = [info["sigma"] for info in client_cal.values() if info["total_steps"] > 0]
        active_qs     = [info["sample_rate"] for info in client_cal.values() if info["total_steps"] > 0]

        for rnd_idx, selected in enumerate(round_schedule, start=1):
            updates = []
            losses = []
            round_steps = 0

            for cid in selected:
                sigma_k = client_cal[cid]["sigma"]
                res = train_client(
                    client_id=cid,
                    global_state_dict=copy.deepcopy(global_state),
                    dataloader=client_loaders[cid],
                    device=device,
                    num_classes=num_classes,
                    use_dp=True,
                    use_groupnorm=True,
                    dp_max_grad_norm=DP_CLIP_NORM,
                    dp_noise_multiplier=sigma_k,
                    dp_delta=DP_DELTA,
                    local_epochs=DP_LOCAL_EPOCHS,
                    lr=cfg.LEARNING_RATE,
                    weight_decay=0.0,
                    max_local_steps=DP_LOCAL_STEPS,
                )
                sd, loss, n_samp, eps_round, round_hist = res
                dp_accountants[cid].accumulate(round_hist)
                round_steps += sum(st for _, _, st in round_hist)
                updates.append((sd, n_samp))
                losses.append(loss)

            global_state = aggregate(updates, strategy="fedavg")
            global_model.load_state_dict(global_state, strict=True)

            last_avg_loss = float(np.mean(losses))
            assert last_avg_loss > 0.0, f"Zero train loss detected at round {rnd_idx}!"

            eps_per_client = [
                dp_accountants[c].get_epsilon(delta=DP_DELTA)[0]
                for c in range(cfg.NUM_CLIENTS)
                if dp_accountants[c].total_steps > 0
            ]
            eps_max  = float(max(eps_per_client))
            eps_mean = float(np.mean(eps_per_client))
            cum_steps_all = sum(dp_accountants[c].total_steps for c in range(cfg.NUM_CLIENTS))

            val_m = evaluate(global_model, val_loader, device, class_names=CLASS_NAMES, verbose=False)
            final_val_m = val_m
            if val_m["macro_f1"] > best_val_f1:
                best_val_f1 = val_m["macro_f1"]
                best_state = copy.deepcopy(global_state)

            round_writer.writerow({
                "epsilon_target":        f"{eps_target:.2f}",
                "round":                 rnd_idx,
                "rounds_total":          DP_ROUNDS,
                "train_loss":            f"{last_avg_loss:.4f}",
                "val_accuracy":          f"{val_m['accuracy']:.4f}",
                "val_macro_f1":          f"{val_m['macro_f1']:.4f}",
                "epsilon_achieved_max":  f"{eps_max:.4f}",
                "epsilon_achieved_mean": f"{eps_mean:.4f}",
                "delta":                 f"{DP_DELTA:.1e}",
                "sigma_min":             f"{min(active_sigmas):.4f}",
                "sigma_max":             f"{max(active_sigmas):.4f}",
                "clip_norm":             f"{DP_CLIP_NORM:.4f}",
                "sample_rate_min":       f"{min(active_qs):.6f}",
                "sample_rate_max":       f"{max(active_qs):.6f}",
                "round_steps_sum":       round_steps,
                "cumulative_steps_sum":  cum_steps_all,
            })
            round_csv.flush()

            log.info(
                "  ε_tgt=%.2f | Rnd %d/%d | Loss=%.4f | Val Acc=%.2f%% | Val F1=%.4f | ε_ach_max=%.4f",
                eps_target, rnd_idx, DP_ROUNDS, last_avg_loss,
                val_m["accuracy"] * 100, val_m["macro_f1"], eps_max,
            )

        elapsed = time.perf_counter() - t_start

        # Verify strict privacy budget satisfaction across ALL clients
        final_eps_map = {
            cid: dp_accountants[cid].get_epsilon(delta=DP_DELTA)[0]
            for cid in range(cfg.NUM_CLIENTS)
            if dp_accountants[cid].total_steps > 0
        }
        achieved_eps = float(max(final_eps_map.values()))
        log.info("  Per-client achieved ε: %s", {k: round(v, 4) for k, v in final_eps_map.items()})
        if achieved_eps > eps_target + 0.02:
            raise RuntimeError(
                f"Privacy budget violated for target={eps_target}: "
                f"achieved={achieved_eps:.4f} > target={eps_target:.4f}"
            )

        # Save DP checkpoint and evaluate ONCE on test set
        ckpt_out = cfg.CHECKPOINTS_DIR / f"fl_dp_eps{eps_target:.1f}_best.pt"
        torch.save({
            "state_dict": best_state,
            "epsilon_target": eps_target,
            "epsilon_achieved": achieved_eps,
            "delta": DP_DELTA,
            "val_macro_f1": best_val_f1,
            "input_dim": input_dim,
            "num_classes": num_classes,
            "use_groupnorm": True,
        }, ckpt_out)

        global_model.load_state_dict(best_state, strict=True)
        test_m = evaluate(global_model, test_loader, device, class_names=CLASS_NAMES, verbose=False)

        total_opt_steps = sum(dp_accountants[c].total_steps for c in range(cfg.NUM_CLIENTS))
        row_sum = {
            "epsilon_target":         f"{eps_target:.2f}",
            "epsilon_achieved":       f"{achieved_eps:.4f}",
            "delta":                  f"{DP_DELTA:.1e}",
            "sigma_min":              f"{min(active_sigmas):.4f}",
            "sigma_max":              f"{max(active_sigmas):.4f}",
            "sigma_mean":             f"{float(np.mean(active_sigmas)):.4f}",
            "clip_norm":              f"{DP_CLIP_NORM:.4f}",
            "sample_rate_min":        f"{min(active_qs):.6f}",
            "sample_rate_max":        f"{max(active_qs):.6f}",
            "total_optimizer_steps":  total_opt_steps,
            "communication_rounds":   DP_ROUNDS,
            "final_train_loss":       f"{last_avg_loss:.4f}",
            "val_accuracy":           f"{final_val_m['accuracy']:.4f}",
            "val_macro_f1":           f"{final_val_m['macro_f1']:.4f}",
            "test_accuracy":          f"{test_m['accuracy']:.4f}",
            "test_macro_f1":          f"{test_m['macro_f1']:.4f}",
            "test_weighted_f1":       f"{test_m['weighted_f1']:.4f}",
            "test_balanced_accuracy": f"{test_m['balanced_accuracy']:.4f}",
            "test_mcc":               f"{test_m['mcc']:.4f}",
            "test_binary_fpr":        f"{test_m['binary_fpr']:.4f}",
            "test_binary_fnr":        f"{test_m['binary_fnr']:.4f}",
            "test_binary_dr":         f"{test_m['binary_dr']:.4f}",
            "training_time_s":        f"{elapsed:.2f}",
        }
        for cname in CLASS_NAMES:
            col = f"f1_{cname.replace(' ', '_')}"
            row_sum[col] = f"{test_m['per_class'].get(cname, {}).get('f1', 0.0):.4f}"

        summary_writer.writerow(row_sum)
        summary_csv.flush()

        t_eps_list.append(eps_target)
        a_eps_list.append(achieved_eps)
        val_acc_list.append(final_val_m["accuracy"])
        val_f1_list.append(final_val_m["macro_f1"])
        test_acc_list.append(test_m["accuracy"])
        test_f1_list.append(test_m["macro_f1"])

        log.info(
            "  FINAL [tgt=%.2f | ach=%.4f]: Test Acc=%.2f%% | Test Macro F1=%.4f | DR=%.2f%% | FPR=%.2f%%",
            eps_target, achieved_eps, test_m["accuracy"] * 100, test_m["macro_f1"],
            test_m["binary_dr"] * 100, test_m["binary_fpr"] * 100,
        )

    round_csv.close()
    summary_csv.close()

    plot_path = cfg.BENCHMARK_PLOTS_DIR / "privacy_utility.png"
    plot_privacy_utility(
        t_eps_list, a_eps_list, val_acc_list, val_f1_list,
        test_acc_list, test_f1_list, baseline_test_acc, baseline_test_f1, plot_path,
    )
    print(dp_summary(t_eps_list, a_eps_list, test_acc_list, test_f1_list,
                     baseline_test_acc, baseline_test_f1))
    print(f"  Round log   : {log_path}")
    print(f"  Summary log : {summary_path}")
    print(f"  Plot saved  : {plot_path}\n")


if __name__ == "__main__":
    run_dp_sweep()
