"""
run_phase5_byzantine.py — Phase 5: Byzantine Attack & Robust Aggregation Suite.

Evaluates adversarial robustness against malicious federated clients:
  Attacks:
    - sign_flip:  Adversarial weight reversal (scaled by gamma=8.0)
    - zero:       Zero-weight null update
    - random:     Gaussian noise perturbation
    - label_flip: Data poisoning (malicious client flips attack flows -> BENIGN)

  Defenses:
    - FedAvg:            Vulnerable baseline
    - Coordinate Median: Robust coordinate-wise median
    - Trimmed Mean:      Coordinate-wise trimmed mean (beta=0.2)
    - Multi-Krum:        Euclidean distance-based neighbor filtering

Validation Protocol:
  - Interim round tracking: VALIDATION set (val_global.npz)
  - Final post-round metrics: TEST set (test_global.npz)
  - Evaluates Accuracy Recovery Ratio and Macro F1 retention.

Usage:
    python run_phase5_byzantine.py
"""
from __future__ import annotations

import copy
import csv
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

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
from attacks.byzantine import apply_byzantine_attack, make_poisoned_loader, is_byzantine
from evaluation.metrics import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ATTACK_ROUNDS = 5
N_BYZANTINE   = 1
ATTACK_GAMMA  = 8.0
LOCAL_EPOCHS  = 1


def run_experiment(
    name:           str,
    aggregation:    str,
    n_byzantine:    int,
    attack_type:    str,
    device:         torch.device,
    input_dim:      int,
    num_classes:    int,
    client_loaders: Dict[int, Any],
    val_loader:     Any,
    test_loader:    Any,
) -> Dict[str, Any]:
    """Execute one multi-round adversarial FL experiment."""
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)

    global_model = build_model(input_dim, num_classes, use_groupnorm=False).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    n_select     = max(1, math.ceil(cfg.CLIENT_FRACTION * cfg.NUM_CLIENTS))

    round_history = []
    start_time = time.perf_counter()

    # Pre-generate poisoned loaders for label_flip attack if active
    active_loaders = {}
    for cid in range(cfg.NUM_CLIENTS):
        if n_byzantine > 0 and is_byzantine(cid, n_byzantine) and attack_type == "label_flip":
            active_loaders[cid] = make_poisoned_loader(
                client_loaders[cid], num_classes, benign_label=0, flip_fraction=1.0, client_id=cid
            )
        else:
            active_loaders[cid] = client_loaders[cid]

    for rnd in range(1, ATTACK_ROUNDS + 1):
        rnd_start = time.perf_counter()
        selected = random.sample(range(cfg.NUM_CLIENTS), k=n_select)

        updates = []
        for cid in selected:
            sd, loss, n = train_client(
                client_id=cid,
                global_state_dict=copy.deepcopy(global_state),
                dataloader=active_loaders[cid],
                device=device,
                num_classes=num_classes,
                use_dp=False,
                use_groupnorm=False,
                local_epochs=LOCAL_EPOCHS,
                lr=cfg.LEARNING_RATE,
            )

            # Apply post-training weight space attack (sign_flip, zero, random)
            if n_byzantine > 0 and is_byzantine(cid, n_byzantine) and attack_type != "label_flip":
                sd = apply_byzantine_attack(
                    global_state=global_state,
                    local_state=sd,
                    attack_type=attack_type,
                    gamma=ATTACK_GAMMA,
                    client_id=cid,
                )

            updates.append((sd, n))

        # Aggregate updates
        global_state = aggregate(updates, strategy=aggregation, byzantine_f=n_byzantine)
        global_model.load_state_dict(global_state, strict=True)

        val_m = evaluate(global_model, val_loader, device, verbose=False)
        rnd_time = time.perf_counter() - rnd_start

        round_history.append({
            "round": rnd,
            "val_accuracy": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "loss": val_m["loss"],
            "time_s": rnd_time,
        })
        log.info(
            "  [%-22s] Rnd %d/%d | Val Acc: %6.2f%% | Macro F1: %.4f | Loss: %.4f",
            name, rnd, ATTACK_ROUNDS, val_m["accuracy"] * 100, val_m["macro_f1"], val_m["loss"]
        )

    total_time = time.perf_counter() - start_time
    test_m = evaluate(global_model, test_loader, device, verbose=False)

    return {
        "name":             name,
        "aggregation":      aggregation,
        "attack_type":      attack_type,
        "n_byzantine":      n_byzantine,
        "test_accuracy":    test_m["accuracy"],
        "test_macro_f1":    test_m["macro_f1"],
        "test_binary_dr":   test_m["binary_dr"],
        "test_binary_fpr":  test_m["binary_fpr"],
        "total_time_s":     total_time,
        "round_history":    round_history,
    }


def plot_byzantine_suite(experiments: List[Dict[str, Any]], save_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available. Skipping plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    colors = {
        "FedAvg_Clean":       "#2ecc71",
        "FedAvg_SignFlip":    "#e74c3c",
        "Median_SignFlip":    "#3498db",
        "TrimmedMean_SignFlip": "#9b59b6",
        "MultiKrum_SignFlip": "#f39c12",
        "FedAvg_LabelFlip":   "#d35400",
        "Median_LabelFlip":   "#1abc9c",
    }

    # Plot 1: Convergence rounds (Accuracy)
    for exp in experiments:
        name = exp["name"]
        color = colors.get(name, "#7f8c8d")
        rounds = [r["round"] for r in exp["round_history"]]
        accs   = [r["val_accuracy"] * 100 for r in exp["round_history"]]
        ax1.plot(rounds, accs, marker="o", linewidth=2.0, color=color, label=name)

    ax1.set_xlabel("Communication Round", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Validation Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Byzantine Attack Convergence Comparison", fontsize=12, fontweight="bold")
    ax1.set_ylim(-5, 105)
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(True, alpha=0.3)

    # Plot 2: Final Test Macro F1 comparison bar chart
    names = [e["name"] for e in experiments]
    f1s   = [e["test_macro_f1"] for e in experiments]
    bar_colors = [colors.get(n, "#7f8c8d") for n in names]

    bars = ax2.barh(names, f1s, color=bar_colors)
    ax2.set_xlabel("Test Macro F1-Score", fontsize=11, fontweight="bold")
    ax2.set_title("Final Intrusion Detection Robustness (Macro F1)", fontsize=12, fontweight="bold")
    ax2.set_xlim(0, 1.05)
    for b in bars:
        ax2.text(b.get_width() + 0.02, b.get_y() + b.get_height()/2, f"{b.get_width():.4f}",
                 va="center", fontsize=8, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Byzantine suite plot saved -> %s", save_path)


def run_phase5() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    input_dim = get_num_features()
    num_classes = get_num_classes()

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=cfg.LOCAL_BATCH_SIZE)
        for cid in range(cfg.NUM_CLIENTS)
    }
    val_loader = load_val_dataloader(batch_size=512)
    test_loader = load_global_test_dataloader(batch_size=512)

    configs = [
        {"name": "FedAvg_Clean",         "aggregation": "fedavg",       "n_byzantine": 0, "attack_type": "sign_flip"},
        {"name": "FedAvg_SignFlip",      "aggregation": "fedavg",       "n_byzantine": 1, "attack_type": "sign_flip"},
        {"name": "Median_SignFlip",      "aggregation": "median",       "n_byzantine": 1, "attack_type": "sign_flip"},
        {"name": "TrimmedMean_SignFlip", "aggregation": "trimmed_mean", "n_byzantine": 1, "attack_type": "sign_flip"},
        {"name": "MultiKrum_SignFlip",   "aggregation": "multi_krum",   "n_byzantine": 1, "attack_type": "sign_flip"},
        {"name": "FedAvg_LabelFlip",     "aggregation": "fedavg",       "n_byzantine": 1, "attack_type": "label_flip"},
        {"name": "Median_LabelFlip",     "aggregation": "median",       "n_byzantine": 1, "attack_type": "label_flip"},
    ]

    all_results = []
    for c in configs:
        log.info("\n%s\n  Starting Experiment: %s\n%s", "=" * 60, c["name"], "=" * 60)
        res = run_experiment(
            name=c["name"],
            aggregation=c["aggregation"],
            n_byzantine=c["n_byzantine"],
            attack_type=c["attack_type"],
            device=device,
            input_dim=input_dim,
            num_classes=num_classes,
            client_loaders=client_loaders,
            val_loader=val_loader,
            test_loader=test_loader,
        )
        all_results.append(res)

    # Save CSV
    log_path = cfg.BENCHMARK_LOGS_DIR / "byzantine_results.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "name", "aggregation", "attack_type", "n_byzantine",
            "test_accuracy", "test_macro_f1", "test_binary_dr", "test_binary_fpr", "total_time_s",
        ])
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "name":          r["name"],
                "aggregation":   r["aggregation"],
                "attack_type":   r["attack_type"],
                "n_byzantine":   r["n_byzantine"],
                "test_accuracy": f"{r['test_accuracy']:.4f}",
                "test_macro_f1": f"{r['test_macro_f1']:.4f}",
                "test_binary_dr": f"{r['test_binary_dr']:.4f}",
                "test_binary_fpr": f"{r['test_binary_fpr']:.4f}",
                "total_time_s":  f"{r['total_time_s']:.2f}",
            })

    plot_path = cfg.BENCHMARK_PLOTS_DIR / "byzantine_resilience.png"
    plot_byzantine_suite(all_results, plot_path)

    # Print summary table
    clean_acc = next(r["test_accuracy"] for r in all_results if r["name"] == "FedAvg_Clean")
    clean_f1  = next(r["test_macro_f1"] for r in all_results if r["name"] == "FedAvg_Clean")

    print("\n" + "=" * 95)
    print("  PHASE 5 BYZANTINE ATTACK & ROBUST AGGREGATION AUDIT TABLE")
    print("=" * 95)
    print(f"  {'Experiment':<24} | {'Aggregator':<12} | {'Attack':<10} | {'Test Acc':>8} | {'Recov %':>8} | {'Macro F1':>8} | {'F1 Ret %':>8}")
    print("-" * 95)
    for r in all_results:
        recov = (r["test_accuracy"] / clean_acc) * 100 if clean_acc > 0 else 0.0
        f1_ret = (r["test_macro_f1"] / clean_f1) * 100 if clean_f1 > 0 else 0.0
        print(
            f"  {r['name']:<24} | {r['aggregation']:<12} | {r['attack_type']:<10} | "
            f"{r['test_accuracy']*100:>7.2f}% | {recov:>7.1f}% | {r['test_macro_f1']:>8.4f} | {f1_ret:>7.1f}%"
        )
    print("=" * 95 + "\n")


if __name__ == "__main__":
    run_phase5()
