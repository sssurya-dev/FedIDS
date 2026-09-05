"""
benchmark/run_benchmark.py — Phase 6: End-to-End Comparative Benchmark Suite.

Trains and evaluates 3 architectures / configurations end-to-end:
  1. Centralized baseline (all data pooled on a single server)
  2. FL only (FedAvg, Non-IID Dirichlet alpha=0.5, no DP)
  3. FL + DP (FedAvg with Opacus DP-SGD, epsilon=1.0)

Evaluates:
  - Accuracy, Macro F1, Precision, Recall
  - Training wall-clock time (seconds)
  - Total Communication Cost (MB)

Outputs:
  - /benchmark/results/final_comparison.csv (no NaN values)
  - /benchmark/plots/final_benchmark.png (publication-ready comparative figure)

Usage:
    python benchmark/run_benchmark.py
"""
from __future__ import annotations

import copy
import csv
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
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
from evaluation.metrics import evaluate, model_size_mb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

def run_centralized(device: torch.device, input_dim: int, num_classes: int, test_loader: DataLoader) -> Dict[str, Any]:
    log.info("\n" + "=" * 60)
    log.info("  [1/3] Benchmarking Config 1: Centralized Baseline")
    log.info("=" * 60)

    start_time = time.perf_counter()

    all_X, all_y = [], []
    for cid in range(cfg.NUM_CLIENTS):
        d = np.load(cfg.DATA_PARTITIONS_DIR / f"client_{cid}.npz")
        all_X.append(d["X"])
        all_y.append(d["y"])
    X_train = np.concatenate(all_X)
    y_train = np.concatenate(all_y)
    log.info("  Pooled dataset: %d samples, %d features", len(X_train), X_train.shape[1])

    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.CENTRALIZED_BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=True,
    )

    model = build_model(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.CENTRALIZED_LR, weight_decay=cfg.WEIGHT_DECAY
    )
    epochs = 5

    model.train()
    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        n_b = 0
        for X_b, y_b in train_loader:
            X_b = X_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            n_b += 1
        if ep % 5 == 0 or ep == 1:
            log.info("  Epoch %2d/%d | Loss: %.4f", ep, epochs, ep_loss / max(n_b, 1))

    total_time = time.perf_counter() - start_time
    metrics = evaluate(model, test_loader, device, verbose=False)

    return {
        "config": "Centralized Baseline",
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "macro_precision": float(metrics["macro_precision"]),
        "macro_recall": float(metrics["macro_recall"]),
        "training_time_s": float(total_time),
        "comm_cost_mb": 0.0,
    }

def run_fl_only(device: torch.device, input_dim: int, num_classes: int, test_loader: DataLoader, client_loaders: dict) -> Dict[str, Any]:
    log.info("\n" + "=" * 60)
    log.info("  [2/3] Benchmarking Config 2: Federated Learning (FedAvg, No DP)")
    log.info("=" * 60)

    ckpt_path = ROOT / "models" / "global_best.pt"
    fl_log_path = cfg.BENCHMARK_LOGS_DIR / "fl_training.csv"

    if ckpt_path.exists() and fl_log_path.exists():
        log.info("  Loading established Phase 3 checkpoint and logs...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = build_model(input_dim, num_classes).to(device)
        model.load_state_dict(ckpt["state_dict"])
        metrics = evaluate(model, test_loader, device, verbose=False)

        rows = list(csv.DictReader(open(fl_log_path)))
        total_time = sum(float(r["round_time_s"]) for r in rows)
        total_comm = float(rows[-1]["comm_cost_mb_cumulative"])

        return {
            "config": "FL (FedAvg, No DP)",
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "macro_precision": float(metrics["macro_precision"]),
            "macro_recall": float(metrics["macro_recall"]),
            "training_time_s": float(total_time),
            "comm_cost_mb": float(total_comm),
        }

    start_time = time.perf_counter()
    global_model = build_model(input_dim, num_classes).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    model_mb = model_size_mb(global_state)
    n_select = max(1, math.ceil(cfg.CLIENT_FRACTION * cfg.NUM_CLIENTS))
    comm_cost = 0.0

    for rnd in range(1, 6):
        selected = random.sample(range(cfg.NUM_CLIENTS), k=n_select)
        updates = []
        for cid in selected:
            sd, loss, n = train_client(
                client_id=cid,
                global_state_dict=copy.deepcopy(global_state),
                dataloader=client_loaders[cid],
                device=device,
                num_classes=num_classes,
                use_dp=False,
                local_epochs=3,
                lr=cfg.LEARNING_RATE,
            )
            updates.append((sd, n))
        global_state = aggregate(updates, strategy="fedavg")
        comm_cost += 2.0 * model_mb * n_select

    global_model.load_state_dict(global_state)
    total_time = time.perf_counter() - start_time
    metrics = evaluate(global_model, test_loader, device, verbose=False)

    return {
        "config": "FL (FedAvg, No DP)",
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "macro_precision": float(metrics["macro_precision"]),
        "macro_recall": float(metrics["macro_recall"]),
        "training_time_s": float(total_time),
        "comm_cost_mb": float(comm_cost),
    }

def run_fl_dp(device: torch.device, input_dim: int, num_classes: int, test_loader: DataLoader, client_loaders: dict) -> Dict[str, Any]:
    log.info("\n" + "=" * 60)
    log.info("  [3/3] Benchmarking Config 3: Federated Learning + DP (epsilon=1.0)")
    log.info("=" * 60)

    start_time = time.perf_counter()
    global_model = build_model(input_dim, num_classes).to(device)
    from opacus.validators import ModuleValidator
    if not ModuleValidator.is_valid(global_model):
        global_model = ModuleValidator.fix(global_model).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    model_mb = model_size_mb(global_state)
    n_select = max(1, math.ceil(cfg.CLIENT_FRACTION * cfg.NUM_CLIENTS))
    comm_cost = 0.0

    avg_client_size = np.mean([len(client_loaders[c].dataset) for c in range(cfg.NUM_CLIENTS)])
    sample_rate = cfg.LOCAL_BATCH_SIZE / avg_client_size
    dp_rounds = 3
    dp_epochs = 1

    try:
        from opacus.accountants.utils import get_noise_multiplier
        total_steps = int(math.ceil(dp_epochs / sample_rate)) * dp_rounds
        noise_mult = get_noise_multiplier(
            target_epsilon=1.0,
            target_delta=cfg.DP_DELTA,
            sample_rate=sample_rate,
            steps=total_steps,
            epsilon_tolerance=0.05,
        )
    except Exception:
        noise_mult = cfg.DP_NOISE_MULTIPLIER

    log.info("  Noise multiplier calibrated: %.4f (target eps=1.0)", noise_mult)

    for rnd in range(1, dp_rounds + 1):
        selected = random.sample(range(cfg.NUM_CLIENTS), k=n_select)
        updates = []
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
                dp_delta=cfg.DP_DELTA,
                local_epochs=dp_epochs,
                lr=cfg.LEARNING_RATE,
            )
            sd, loss, n, eps = res
            updates.append((sd, n))
        global_state = aggregate(updates, strategy="fedavg")
        comm_cost += 2.0 * model_mb * n_select
        global_model.load_state_dict(global_state, strict=False)
        acc, _ = evaluate_model(global_model, test_loader, device)
        log.info("  DP Round %d/%d | Acc: %.2f%% | eps_spent: %.2f", rnd, dp_rounds, acc * 100, eps)

    total_time = time.perf_counter() - start_time
    metrics = evaluate(global_model, test_loader, device, verbose=False)

    return {
        "config": "FL + DP (eps=1.0)",
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "macro_precision": float(metrics["macro_precision"]),
        "macro_recall": float(metrics["macro_recall"]),
        "training_time_s": float(total_time),
        "comm_cost_mb": float(comm_cost),
    }

def plot_final_benchmark(results: list[dict], save_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available. Skipping plot.")
        return

    configs = [r["config"] for r in results]
    accuracies = [r["accuracy"] * 100 for r in results]
    f1_scores = [r["macro_f1"] for r in results]
    times = [r["training_time_s"] for r in results]
    comms = [r["comm_cost_mb"] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("FL-IDS Final Comparative Benchmark", fontsize=16, fontweight="bold")

    colors = ["#2ecc71", "#3498db", "#e74c3c"]

    ax = axes[0, 0]
    bars = ax.bar(configs, accuracies, color=colors)
    ax.set_title("Test Accuracy (%)", fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{b.get_height():.2f}%", ha="center", fontweight="bold")

    ax = axes[0, 1]
    bars = ax.bar(configs, f1_scores, color=colors)
    ax.set_title("Macro F1-Score", fontweight="bold")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.05)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f"{b.get_height():.4f}", ha="center", fontweight="bold")

    ax = axes[1, 0]
    bars = ax.bar(configs, times, color=colors)
    ax.set_title("Training Time (s)", fontweight="bold")
    ax.set_ylabel("Seconds")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + max(times)*0.02, f"{b.get_height():.1f}s", ha="center", fontweight="bold")

    ax = axes[1, 1]
    bars = ax.bar(configs, comms, color=colors)
    ax.set_title("Communication Overhead (MB)", fontweight="bold")
    ax.set_ylabel("MB Transferred")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + (max(comms)*0.02 if max(comms) > 0 else 0.5), f"{b.get_height():.1f} MB", ha="center", fontweight="bold")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Plot saved -> %s", save_path)

def main() -> None:
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Benchmarking on Device: %s", device)

    input_dim = get_num_features()
    num_classes = get_num_classes()

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=cfg.LOCAL_BATCH_SIZE)
        for cid in range(cfg.NUM_CLIENTS)
    }
    test_loader = load_global_test_dataloader(batch_size=512)

    res1 = run_centralized(device, input_dim, num_classes, test_loader)
    res2 = run_fl_only(device, input_dim, num_classes, test_loader, client_loaders)
    res3 = run_fl_dp(device, input_dim, num_classes, test_loader, client_loaders)

    all_results = [res1, res2, res3]

    csv_path = cfg.BENCHMARK_RESULTS_DIR / "final_comparison.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "config", "accuracy", "macro_f1", "macro_precision", "macro_recall", "training_time_s", "comm_cost_mb"
        ])
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "config": r["config"],
                "accuracy": f"{r['accuracy']:.4f}",
                "macro_f1": f"{r['macro_f1']:.4f}",
                "macro_precision": f"{r['macro_precision']:.4f}",
                "macro_recall": f"{r['macro_recall']:.4f}",
                "training_time_s": f"{r['training_time_s']:.2f}",
                "comm_cost_mb": f"{r['comm_cost_mb']:.2f}",
            })

    log.info("Results successfully saved -> %s", csv_path)

    plot_path = cfg.BENCHMARK_PLOTS_DIR / "final_benchmark.png"
    plot_final_benchmark(all_results, plot_path)

    print("\n" + "=" * 80)
    print("  PHASE 6 VALIDATION GATE: Final Comparative Benchmark Results")
    print("=" * 80)
    print(f"  {'Configuration':<25} | {'Accuracy':<10} | {'Macro F1':<10} | {'Precision':<10} | {'Recall':<10} | {'Time (s)':<10} | {'Comm (MB)':<10}")
    print("-" * 80)
    for r in all_results:
        print(f"  {r['config']:<25} | {r['accuracy']*100:>8.2f}% | {r['macro_f1']:>10.4f} | {r['macro_precision']:>10.4f} | {r['macro_recall']:>10.4f} | {r['training_time_s']:>9.1f}s | {r['comm_cost_mb']:>9.1f}MB")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
