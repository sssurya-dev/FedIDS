"""
run_phase4_dp.py — Phase 4: Differential Privacy Evaluation Sweep.

Runs FL training with DP-SGD (Opacus) across multiple epsilon targets [0.5, 1.0, 5.0, 10.0]
and records the privacy-utility tradeoff.

Antigravity Validation Gate:
  - Execute FL+DP run at epsilon=1.0.
  - Verify via output logs that model retains >80% of its non-DP accuracy.
  - Generate the Privacy-Utility tradeoff curve plot in /benchmark/plots/privacy_utility.png.

Usage:
    python run_phase4_dp.py
"""
from __future__ import annotations

import argparse
import copy
import csv
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from data_loader import (
    load_client_dataloader,
    load_global_test_dataloader,
    get_num_features,
    get_num_classes,
)
from models.net import build_model
from client.client import train_client, evaluate_model
from server.aggregator import aggregate
from evaluation.metrics import evaluate
from privacy.dp_mechanism import dp_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DP_ROUNDS       = 3
DP_LOCAL_EPOCHS = 1
DP_EPSILONS     = [0.5, 1.0, 5.0, 10.0]
DP_DELTA        = cfg.DP_DELTA

def plot_privacy_utility(
    epsilons: list[float],
    accuracies: list[float],
    f1_scores: list[float],
    baseline_acc: float,
    baseline_f1: float,
    save_path: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available. Skipping plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Subplot 1: Accuracy
    ax1.axhline(baseline_acc * 100, color="green", linestyle="--", linewidth=2, label=f"Non-DP Baseline ({baseline_acc*100:.2f}%)")
    ax1.axhline(baseline_acc * 100 * 0.80, color="orange", linestyle=":", linewidth=1.5, label="80% Retention Threshold")

    acc_pcts = [a * 100 for a in accuracies]
    eps_labels = [str(e) for e in epsilons]
    ax1.plot(eps_labels, acc_pcts, marker="o", color="#2980b9", linewidth=2.5, markersize=8, label="DP-SGD (Accuracy)")

    for i, (e, a) in enumerate(zip(epsilons, acc_pcts)):
        retention = (a / (baseline_acc * 100)) * 100 if baseline_acc > 0 else 0
        ax1.annotate(f"{a:.2f}%\n({retention:.1f}% ret)", (i, a), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, fontweight="bold")

    ax1.set_xlabel("Target Epsilon (ε)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Global Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("DP-SGD Accuracy vs Epsilon", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.legend(fontsize=9, loc="lower right")
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Macro F1
    ax2.axhline(baseline_f1, color="green", linestyle="--", linewidth=2, label=f"Non-DP Baseline (F1={baseline_f1:.4f})")
    ax2.plot(eps_labels, f1_scores, marker="s", color="#e67e22", linewidth=2.5, markersize=8, label="DP-SGD (Macro F1)")

    for i, (e, f) in enumerate(zip(epsilons, f1_scores)):
        ret_f1 = (f / baseline_f1) * 100 if baseline_f1 > 0 else 0
        ax2.annotate(f"{f:.4f}\n({ret_f1:.1f}% ret)", (i, f), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, fontweight="bold")

    ax2.set_xlabel("Target Epsilon (ε)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Macro F1-Score", fontsize=11, fontweight="bold")
    ax2.set_title("DP-SGD Macro F1 vs Epsilon (Minority Class Degradation)", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("FL-IDS Differential Privacy Tradeoff (Accuracy & Macro F1)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Privacy-Utility tradeoff plot saved -> %s", save_path)

def run_dp_sweep() -> None:
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    input_dim   = get_num_features()
    num_classes = get_num_classes()

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=cfg.LOCAL_BATCH_SIZE)
        for cid in range(cfg.NUM_CLIENTS)
    }
    test_loader = load_global_test_dataloader(batch_size=512)

    ckpt_path = ROOT / "models" / "global_best.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        m_base = build_model(input_dim, num_classes).to(device)
        m_base.load_state_dict(ckpt["state_dict"])
        base_metrics = evaluate(m_base, test_loader, device, verbose=False)
        baseline_acc = float(base_metrics["accuracy"])
        baseline_f1 = float(base_metrics["macro_f1"])
        log.info("Baseline (non-DP) Phase 3: Acc=%.2f%% | Macro F1=%.4f", baseline_acc * 100, baseline_f1)
    else:
        log.warning("No Phase 3 checkpoint found. Using default baseline.")
        baseline_acc = 0.9906
        baseline_f1 = 0.8437

    log_path = cfg.BENCHMARK_LOGS_DIR / "dp_sweep.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = open(log_path, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "epsilon_target", "round", "train_loss", "val_accuracy",
        "macro_f1", "epsilon_spent",
    ])
    writer.writeheader()

    epsilon_results = []
    accuracy_results = []
    f1_results = []
    n_select = max(1, math.ceil(cfg.CLIENT_FRACTION * cfg.NUM_CLIENTS))

    avg_client_size = np.mean([len(client_loaders[c].dataset) for c in range(cfg.NUM_CLIENTS)])
    sample_rate = cfg.LOCAL_BATCH_SIZE / avg_client_size

    for eps_target in DP_EPSILONS:
        log.info("\n%s\n  DP Sweep: target epsilon = %.1f\n%s", "=" * 50, eps_target, "=" * 50)

        random.seed(cfg.RANDOM_SEED)
        np.random.seed(cfg.RANDOM_SEED)
        torch.manual_seed(cfg.RANDOM_SEED)

        global_model = build_model(input_dim, num_classes).to(device)
        from opacus.validators import ModuleValidator
        if not ModuleValidator.is_valid(global_model):
            global_model = ModuleValidator.fix(global_model).to(device)
        global_state = copy.deepcopy(global_model.state_dict())

        try:
            from opacus.accountants.utils import get_noise_multiplier
            total_steps = int(math.ceil(DP_LOCAL_EPOCHS / sample_rate)) * DP_ROUNDS
            noise_mult = get_noise_multiplier(
                target_epsilon=eps_target,
                target_delta=DP_DELTA,
                sample_rate=sample_rate,
                steps=total_steps,
                epsilon_tolerance=0.05,
            )
        except Exception as e:
            log.warning("Noise calibration fallback for eps=%.1f: %s", eps_target, e)
            noise_mult = max(0.4, 2.0 / math.sqrt(eps_target))

        log.info("  Calibrated noise multiplier sigma=%.4f", noise_mult)

        best_acc = 0.0
        for rnd in range(1, DP_ROUNDS + 1):
            selected = random.sample(range(cfg.NUM_CLIENTS), k=n_select)
            updates = []
            round_losses = []
            eps_spent_list = []

            for cid in selected:
                res = train_client(
                    client_id=cid,
                    global_state_dict=copy.deepcopy(global_state),
                    dataloader=client_loaders[cid],
                    device=device,
                    num_classes=num_classes,
                    use_dp=True,
                    dp_max_grad_norm=cfg.DP_MAX_GRAD_NORM,
                    dp_noise_multiplier=noise_mult,
                    dp_delta=DP_DELTA,
                    local_epochs=DP_LOCAL_EPOCHS,
                    lr=cfg.LEARNING_RATE,
                )
                sd, loss, n_samples, epsilon = res
                updates.append((sd, n_samples))
                round_losses.append(loss)
                eps_spent_list.append(epsilon)

            global_state = aggregate(updates, strategy="fedavg")
            global_model.load_state_dict(global_state, strict=False)

            avg_loss = float(np.mean(round_losses))
            avg_eps = float(np.mean(eps_spent_list))

            if rnd == DP_ROUNDS:
                metrics_rnd = evaluate(global_model, test_loader, device, verbose=False)
                acc = metrics_rnd["accuracy"]
                f1 = metrics_rnd["macro_f1"]
            else:
                acc, _ = evaluate_model(global_model, test_loader, device)
                f1 = 0.0

            if acc > best_acc:
                best_acc = acc

            writer.writerow({
                "epsilon_target": eps_target,
                "round": rnd,
                "train_loss": f"{avg_loss:.4f}",
                "val_accuracy": f"{acc:.4f}",
                "macro_f1": f"{f1:.4f}",
                "epsilon_spent": f"{avg_eps:.4f}",
            })
            csv_file.flush()

            log.info("  eps=%.1f | Rnd %d/%d | Acc: %.2f%% | Macro F1: %.4f | eps_spent: %.2f",
                     eps_target, rnd, DP_ROUNDS, acc * 100, f1, avg_eps)

        epsilon_results.append(eps_target)
        accuracy_results.append(metrics_rnd["accuracy"])
        f1_results.append(metrics_rnd["macro_f1"])

        log.info("  Result: eps=%.1f -> Final Acc: %.2f%% | Macro F1: %.4f",
                 eps_target, metrics_rnd["accuracy"] * 100, metrics_rnd["macro_f1"])

    csv_file.close()

    plot_path = cfg.BENCHMARK_PLOTS_DIR / "privacy_utility.png"
    plot_privacy_utility(epsilon_results, accuracy_results, f1_results, baseline_acc, baseline_f1, plot_path)

    print("\n" + "=" * 80)
    print("  PHASE 4 AUDIT REPORT: Differential Privacy Tradeoff Table")
    print("=" * 80)
    print(f"  Non-DP Baseline: Accuracy = {baseline_acc*100:.2f}% | Macro F1 = {baseline_f1:.4f}")
    print("-" * 80)
    print(f"  {'Target Epsilon':<15} | {'Accuracy':<10} | {'Acc Retention':<16} | {'Macro F1':<10} | {'F1 Retention':<16}")
    print("-" * 80)
    for eps, acc, f1 in zip(epsilon_results, accuracy_results, f1_results):
        acc_ret = (acc / baseline_acc) * 100
        f1_ret = (f1 / baseline_f1) * 100 if baseline_f1 > 0 else 0
        print(f"  eps = {eps:<8.1f} | {acc*100:>8.2f}% | {acc_ret:>14.2f}% | {f1:>10.4f} | {f1_ret:>14.2f}%")
    print("=" * 80)

    idx_1 = epsilon_results.index(1.0) if 1.0 in epsilon_results else 0
    acc_eps1 = accuracy_results[idx_1]
    f1_eps1 = f1_results[idx_1]
    retention_pct = (acc_eps1 / baseline_acc) * 100
    retention_f1_pct = (f1_eps1 / baseline_f1) * 100

    print(f"\n  Raw Formulas (evaluated relative to FL-no-DP baseline):")
    print(f"  Accuracy Retention (eps=1.0): ({acc_eps1:.4f} / {baseline_acc:.4f}) * 100 = {retention_pct:.2f}%")
    print(f"  Macro F1 Retention (eps=1.0): ({f1_eps1:.4f} / {baseline_f1:.4f}) * 100 = {retention_f1_pct:.2f}%")
    if retention_f1_pct < retention_pct - 20.0:
        print(f"\n  FINDING: DP disproportionately degrades detection of minority attack classes")
        print(f"  (Macro F1 retention is {retention_f1_pct:.1f}% vs Accuracy retention of {retention_pct:.1f}%),")
        print(f"  as gradient noise obscures small-cluster attack signals even though majority benign flows dominate overall accuracy.")
    print(f"\n  Validation Gate (>80% accuracy retention): {'PASSED' if retention_pct >= 80.0 else 'FAILED'}")
    print(f"  Plot Saved:   {plot_path}")
    print(f"  Logs Saved:   {log_path}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_dp_sweep()
