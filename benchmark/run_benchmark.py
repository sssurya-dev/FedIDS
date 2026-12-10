"""
benchmark/run_benchmark.py — Comparative Benchmark Suite.

BUG-6 FIX: Checkpoint contamination removed.
  Every benchmark configuration now trains FRESH from scratch using the
  same experiment protocol (same rounds, epochs, seed).  Old checkpoints
  are NEVER silently loaded.  If you want to extend a previous run, do so
  explicitly and document it.

Training budget equalisation:
  All three configurations use the same TOTAL compute budget so that
  comparisons are fair:
    - Centralized: BENCH_EPOCHS epochs on pooled data
    - FL No-DP:    BENCH_ROUNDS rounds × BENCH_LOCAL_EPOCHS per client
    - FL + DP:     BENCH_ROUNDS rounds × BENCH_DP_EPOCHS per client
                   (fewer local epochs per round to stay within DP budget)

Benchmark evaluations:
  - During training: VALIDATION set (val_global.npz) for convergence tracking.
  - Final report:    TEST set (test_global.npz), evaluated ONCE per config.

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
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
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
from evaluation.metrics import evaluate, model_size_mb
from privacy.dp_mechanism import (
    compute_noise_multiplier,
    CumulativeRDPAccountant,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical benchmark protocol — SAME for all runs
# (Change these to change the protocol; document the change in the paper.)
# ---------------------------------------------------------------------------
BENCH_SEED         = cfg.RANDOM_SEED   # 42
BENCH_ROUNDS       = 10                # FL communication rounds
BENCH_LOCAL_EPOCHS = 1                 # local epochs per round (non-DP)
BENCH_DP_EPOCHS    = 1                 # local epochs per round (DP)
BENCH_DP_STEPS     = 50                # bounded local steps per client per round for DP
BENCH_EPOCHS       = 5                 # centralized epochs (comparable compute)
BENCH_DP_EPSILON   = 1.0               # target epsilon for the DP configuration
BENCH_FRACTION     = cfg.CLIENT_FRACTION


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Config 1 — Centralized Baseline
# ---------------------------------------------------------------------------

def run_centralized(
    device:      torch.device,
    input_dim:   int,
    num_classes: int,
    val_loader:  DataLoader,
    test_loader: DataLoader,
) -> Dict[str, Any]:
    log.info("\n%s\n  [1/3] Centralized Baseline\n%s", "="*60, "="*60)
    _seed_all(BENCH_SEED)
    start_time = time.perf_counter()

    # Pool all CLIENT training data (never touches val or test)
    all_X, all_y = [], []
    for cid in range(cfg.NUM_CLIENTS):
        d = np.load(cfg.DATA_PARTITIONS_DIR / f"client_{cid}.npz")
        all_X.append(d["X"]); all_y.append(d["y"])
    X_train = np.concatenate(all_X)
    y_train = np.concatenate(all_y)
    log.info("  Pooled training: %d samples, %d features", len(X_train), X_train.shape[1])

    train_ds     = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.CENTRALIZED_BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=True)

    model     = build_model(input_dim, num_classes, use_groupnorm=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.CENTRALIZED_LR,
                                 weight_decay=cfg.WEIGHT_DECAY)

    best_val_f1    = -1.0
    best_state     = copy.deepcopy(model.state_dict())

    model.train()
    for ep in range(1, BENCH_EPOCHS + 1):
        ep_loss = 0.0; n_b = 0
        for X_b, y_b in train_loader:
            X_b = X_b.to(device); y_b = y_b.to(device)
            optimizer.zero_grad()
            out = model(X_b); loss = criterion(out, y_b)
            loss.backward(); optimizer.step()
            ep_loss += loss.item(); n_b += 1

        # Checkpoint selection on VALIDATION set
        val_m = evaluate(model, val_loader, device, verbose=False)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_state  = copy.deepcopy(model.state_dict())

        if ep % 2 == 0 or ep == 1:
            log.info("  Epoch %2d/%d | Loss: %.4f | Val F1: %.4f",
                     ep, BENCH_EPOCHS, ep_loss / max(n_b, 1), val_m["macro_f1"])

    total_time = time.perf_counter() - start_time

    # Final evaluation on TEST set
    model.load_state_dict(best_state)
    test_m = evaluate(model, test_loader, device, verbose=False)

    return {
        "config":           "Centralized Baseline",
        "accuracy":         float(test_m["accuracy"]),
        "macro_f1":         float(test_m["macro_f1"]),
        "macro_precision":  float(test_m["macro_precision"]),
        "macro_recall":     float(test_m["macro_recall"]),
        "training_time_s":  float(total_time),
        "comm_cost_mb":     0.0,
        "epsilon":          None,
    }


# ---------------------------------------------------------------------------
# Config 2 — Federated Learning (FedAvg, No DP)
# ---------------------------------------------------------------------------

def run_fl_only(
    device:         torch.device,
    input_dim:      int,
    num_classes:    int,
    val_loader:     DataLoader,
    test_loader:    DataLoader,
    client_loaders: dict,
) -> Dict[str, Any]:
    log.info("\n%s\n  [2/3] FL (FedAvg, No DP) — %d rounds × %d local epochs\n%s",
             "="*60, BENCH_ROUNDS, BENCH_LOCAL_EPOCHS, "="*60)
    # BUG-6 FIX: Always train fresh. No checkpoint loading.
    _seed_all(BENCH_SEED)
    start_time = time.perf_counter()

    global_model = build_model(input_dim, num_classes, use_groupnorm=False).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    model_mb     = model_size_mb(global_state)
    n_select     = max(1, math.ceil(BENCH_FRACTION * cfg.NUM_CLIENTS))
    comm_cost    = 0.0
    best_val_f1  = -1.0
    best_state   = copy.deepcopy(global_state)

    for rnd in range(1, BENCH_ROUNDS + 1):
        selected = random.sample(range(cfg.NUM_CLIENTS), k=n_select)
        updates  = []
        for cid in selected:
            sd, loss, n = train_client(
                client_id=cid,
                global_state_dict=copy.deepcopy(global_state),
                dataloader=client_loaders[cid],
                device=device,
                num_classes=num_classes,
                use_dp=False,
                use_groupnorm=False,
                local_epochs=BENCH_LOCAL_EPOCHS,
                lr=cfg.LEARNING_RATE,
            )
            updates.append((sd, n))
        global_state = aggregate(updates, strategy="fedavg")
        global_model.load_state_dict(global_state, strict=True)
        comm_cost   += 2.0 * model_mb * n_select

        # Checkpoint on VALIDATION set
        val_m = evaluate(global_model, val_loader, device, verbose=False)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_state  = copy.deepcopy(global_state)
        log.info("  Rnd %2d/%d | Val Acc=%.2f%% | Val F1=%.4f | Comm=%.1fMB",
                 rnd, BENCH_ROUNDS, val_m["accuracy"]*100, val_m["macro_f1"], comm_cost)

    total_time = time.perf_counter() - start_time

    # Final evaluation on TEST set
    global_model.load_state_dict(best_state, strict=True)
    test_m = evaluate(global_model, test_loader, device, verbose=False)

    return {
        "config":           "FL (FedAvg, No DP)",
        "accuracy":         float(test_m["accuracy"]),
        "macro_f1":         float(test_m["macro_f1"]),
        "macro_precision":  float(test_m["macro_precision"]),
        "macro_recall":     float(test_m["macro_recall"]),
        "training_time_s":  float(total_time),
        "comm_cost_mb":     float(comm_cost),
        "epsilon":          None,
    }


# ---------------------------------------------------------------------------
# Config 3 — Federated Learning + DP-SGD
# ---------------------------------------------------------------------------

def run_fl_dp(
    device:         torch.device,
    input_dim:      int,
    num_classes:    int,
    val_loader:     DataLoader,
    test_loader:    DataLoader,
    client_loaders: dict,
) -> Dict[str, Any]:
    log.info(
        "\n%s\n  [3/3] FL + DP-SGD (ε_target=%.1f) — %d rounds × %d local epochs\n%s",
        "="*60, BENCH_DP_EPSILON, BENCH_ROUNDS, BENCH_DP_EPOCHS, "="*60,
    )
    # BUG-6 FIX: Always train fresh. No checkpoint loading.
    _seed_all(BENCH_SEED)

    # BUG-5 FIX: GroupNorm from the start for DP compatibility
    global_model = build_model(input_dim, num_classes, use_groupnorm=True).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    model_mb     = model_size_mb(global_state)
    n_select     = max(1, math.ceil(BENCH_FRACTION * cfg.NUM_CLIENTS))

    # Compute noise multiplier for the entire DP experiment budget
    avg_client_size = float(np.mean([
        len(client_loaders[c].dataset) for c in range(cfg.NUM_CLIENTS)
    ]))
    sample_rate = cfg.LOCAL_BATCH_SIZE / avg_client_size
    total_steps = BENCH_DP_STEPS * BENCH_ROUNDS

    # BUG-4 FIX: No heuristic fallback — raises on failure
    noise_mult = compute_noise_multiplier(
        target_epsilon=BENCH_DP_EPSILON,
        target_delta=cfg.DP_DELTA,
        sample_rate=sample_rate,
        steps=total_steps,
    )
    log.info("  Calibrated σ=%.4f | sample_rate=%.5f | total_steps=%d",
             noise_mult, sample_rate, total_steps)

    # BUG-3 FIX: Persistent accountants across rounds
    dp_accountants = {cid: CumulativeRDPAccountant() for cid in range(cfg.NUM_CLIENTS)}

    start_time  = time.perf_counter()
    comm_cost   = 0.0
    best_val_f1 = -1.0
    best_state  = copy.deepcopy(global_state)

    for rnd in range(1, BENCH_ROUNDS + 1):
        selected = random.sample(range(cfg.NUM_CLIENTS), k=n_select)
        updates  = []
        for cid in selected:
            res = train_client(
                client_id=cid,
                global_state_dict=copy.deepcopy(global_state),
                dataloader=client_loaders[cid],
                device=device,
                num_classes=num_classes,
                use_dp=True,
                use_groupnorm=True,
                dp_max_grad_norm=cfg.DP_MAX_GRAD_NORM,
                dp_noise_multiplier=noise_mult,
                dp_delta=cfg.DP_DELTA,
                local_epochs=BENCH_DP_EPOCHS,
                lr=cfg.LEARNING_RATE,
                weight_decay=0.0,
                max_local_steps=BENCH_DP_STEPS,
            )
            sd, loss, n_samp, _, round_hist = res
            dp_accountants[cid].accumulate(round_hist)
            updates.append((sd, n_samp))

        global_state = aggregate(updates, strategy="fedavg")
        global_model.load_state_dict(global_state, strict=True)
        comm_cost   += 2.0 * model_mb * n_select

        # True cumulative epsilon
        eps_now = max(
            dp_accountants[cid].get_epsilon(delta=cfg.DP_DELTA)[0]
            for cid in selected if dp_accountants[cid].total_steps > 0
        )

        # Checkpoint on VALIDATION set
        val_m = evaluate(global_model, val_loader, device, verbose=False)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_state  = copy.deepcopy(global_state)
        log.info(
            "  Rnd %2d/%d | Val Acc=%.2f%% | Val F1=%.4f | ε_total=%.4f | Comm=%.1fMB",
            rnd, BENCH_ROUNDS, val_m["accuracy"]*100, val_m["macro_f1"], eps_now, comm_cost,
        )

    total_time = time.perf_counter() - start_time

    # Final cumulative epsilon
    final_eps = max(
        dp_accountants[cid].get_epsilon(delta=cfg.DP_DELTA)[0]
        for cid in range(cfg.NUM_CLIENTS)
        if dp_accountants[cid].total_steps > 0
    )
    log.info("  TRUE cumulative ε = %.4f (δ=%.0e) [record-level DP]",
             final_eps, cfg.DP_DELTA)

    # Final evaluation on TEST set
    global_model.load_state_dict(best_state, strict=True)
    test_m = evaluate(global_model, test_loader, device, verbose=False)

    return {
        "config":           f"FL + DP (ε_target={BENCH_DP_EPSILON})",
        "accuracy":         float(test_m["accuracy"]),
        "macro_f1":         float(test_m["macro_f1"]),
        "macro_precision":  float(test_m["macro_precision"]),
        "macro_recall":     float(test_m["macro_recall"]),
        "training_time_s":  float(total_time),
        "comm_cost_mb":     float(comm_cost),
        "epsilon":          float(final_eps),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_final_benchmark(results: list[dict], save_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available. Skipping plot.")
        return

    configs     = [r["config"] for r in results]
    accuracies  = [r["accuracy"] * 100 for r in results]
    f1_scores   = [r["macro_f1"]       for r in results]
    times       = [r["training_time_s"]for r in results]
    comms       = [r["comm_cost_mb"]   for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"FL-IDS Comparative Benchmark\n"
        f"({BENCH_ROUNDS} rounds, seed={BENCH_SEED}, val→best ckpt→test)",
        fontsize=14, fontweight="bold",
    )
    colors = ["#2ecc71", "#3498db", "#e74c3c"]

    def _bar(ax, vals, title, ylabel, fmt="{:.2f}"):
        bars = ax.bar(configs, vals, color=colors[:len(vals)])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() * 1.01,
                    fmt.format(b.get_height()), ha="center", fontsize=9, fontweight="bold")
        ax.set_xticklabels(configs, rotation=10, ha="right", fontsize=8)

    _bar(axes[0,0], accuracies, "Test Accuracy (%)",      "Accuracy (%)", "{:.2f}%")
    _bar(axes[0,1], f1_scores,  "Test Macro F1-Score",    "F1 Score",     "{:.4f}")
    _bar(axes[1,0], times,      "Training Time (s)",       "Seconds",      "{:.1f}s")
    _bar(axes[1,1], comms,      "Communication Cost (MB)", "MB",           "{:.1f} MB")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Benchmark plot saved → %s", save_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    _seed_all(BENCH_SEED)

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim   = get_num_features()
    num_classes = get_num_classes()

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=cfg.LOCAL_BATCH_SIZE)
        for cid in range(cfg.NUM_CLIENTS)
    }
    val_loader  = load_val_dataloader(batch_size=512)
    test_loader = load_global_test_dataloader(batch_size=512)

    log.info(
        "Benchmark device: %s | input_dim=%d | classes=%d",
        device, input_dim, num_classes,
    )
    log.info(
        "Protocol: %d rounds | local_epochs=%d (non-DP) / %d (DP) | seed=%d",
        BENCH_ROUNDS, BENCH_LOCAL_EPOCHS, BENCH_DP_EPOCHS, BENCH_SEED,
    )

    res1 = run_centralized(device, input_dim, num_classes, val_loader, test_loader)
    res2 = run_fl_only(device, input_dim, num_classes, val_loader, test_loader, client_loaders)
    res3 = run_fl_dp(device, input_dim, num_classes, val_loader, test_loader, client_loaders)

    all_results = [res1, res2, res3]

    # Save results CSV
    csv_path = cfg.BENCHMARK_RESULTS_DIR / "final_comparison.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "config", "accuracy", "macro_f1", "macro_precision",
            "macro_recall", "training_time_s", "comm_cost_mb", "epsilon",
        ])
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "config":           r["config"],
                "accuracy":         f"{r['accuracy']:.4f}",
                "macro_f1":         f"{r['macro_f1']:.4f}",
                "macro_precision":  f"{r['macro_precision']:.4f}",
                "macro_recall":     f"{r['macro_recall']:.4f}",
                "training_time_s":  f"{r['training_time_s']:.2f}",
                "comm_cost_mb":     f"{r['comm_cost_mb']:.2f}",
                "epsilon":          f"{r['epsilon']:.4f}" if r["epsilon"] else "inf",
            })
    log.info("Results → %s", csv_path)

    plot_path = cfg.BENCHMARK_PLOTS_DIR / "final_benchmark.png"
    plot_final_benchmark(all_results, plot_path)

    # Print summary
    print("\n" + "="*90)
    print("  FL-IDS BENCHMARK RESULTS (val-selected checkpoints, test set evaluation)")
    print("="*90)
    print(f"  {'Config':<30} | {'Accuracy':>9} | {'Macro F1':>9} | "
          f"{'Precision':>9} | {'Recall':>9} | {'Time(s)':>8} | {'Comm(MB)':>8} | ε")
    print("-"*90)
    for r in all_results:
        eps_str = f"{r['epsilon']:.4f}" if r["epsilon"] else "∞"
        print(
            f"  {r['config']:<30} | {r['accuracy']*100:>8.2f}% | "
            f"{r['macro_f1']:>9.4f} | {r['macro_precision']:>9.4f} | "
            f"{r['macro_recall']:>9.4f} | {r['training_time_s']:>7.1f}s | "
            f"{r['comm_cost_mb']:>7.1f}MB | {eps_str}"
        )
    print("="*90)
    print(
        "\n  NOTE: ε is cumulative record-level DP. ∞ = no privacy guarantee.\n"
        f"  Checkpoint selection: validation Macro F1 | "
        f"Final evaluation: test set (once)\n"
        f"  Rounds={BENCH_ROUNDS} | local_epochs(non-DP)={BENCH_LOCAL_EPOCHS} | "
        f"local_epochs(DP)={BENCH_DP_EPOCHS} | seed={BENCH_SEED}\n"
    )


if __name__ == "__main__":
    main()
