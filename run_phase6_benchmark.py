"""
run_phase6_benchmark.py — Phase 6: Full Benchmark Suite & Visualization.

Generates all publication-ready plots and the final benchmark report:
  1. Centralized baseline (upper bound comparison)
  2. FL convergence curve (from Phase 3 CSV)
  3. Privacy-utility tradeoff (from Phase 4 CSV)
  4. Byzantine resilience comparison (from Phase 5 CSV)
  5. Confusion matrix heatmap
  6. Data distribution recap
  7. Final Markdown report

Usage:
    python run_phase6_benchmark.py
"""
from __future__ import annotations

import copy
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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
from evaluation.metrics import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

def train_centralized_baseline(device: torch.device) -> dict:
    """Train a standard centralized model on ALL client data combined."""
    log.info("Training centralized baseline...")

    input_dim = get_num_features()
    num_classes = get_num_classes()

    all_X, all_y = [], []
    for cid in range(cfg.NUM_CLIENTS):
        d = np.load(cfg.DATA_PARTITIONS_DIR / f"client_{cid}.npz")
        all_X.append(d["X"])
        all_y.append(d["y"])
    X_train = np.concatenate(all_X)
    y_train = np.concatenate(all_y)
    log.info("Centralized training set: %d samples, %d features",
             len(X_train), X_train.shape[1])

    from torch.utils.data import TensorDataset
    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.CENTRALIZED_BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=True,
    )
    test_loader = load_global_test_dataloader(batch_size=512)

    model = build_model(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.CENTRALIZED_LR, weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.CENTRALIZED_EPOCHS,
    )

    log_path = cfg.BENCHMARK_LOGS_DIR / "centralized_training.csv"
    csv_file = open(log_path, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "epoch", "train_loss", "val_accuracy", "macro_f1",
    ])
    writer.writeheader()

    best_acc = 0.0
    for epoch in range(1, cfg.CENTRALIZED_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        metrics = evaluate(model, test_loader, device, verbose=False)
        writer.writerow({
            "epoch": epoch,
            "train_loss": f"{avg_loss:.4f}",
            "val_accuracy": f"{metrics['accuracy']:.4f}",
            "macro_f1": f"{metrics['macro_f1']:.4f}",
        })
        csv_file.flush()

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "accuracy": best_acc,
            }, ROOT / "models" / "centralized_best.pt")

        if epoch % 5 == 0 or epoch == 1:
            log.info("  Epoch %2d/%d | Loss: %.4f | Acc: %.2f%% | F1: %.4f",
                     epoch, cfg.CENTRALIZED_EPOCHS, avg_loss,
                     metrics["accuracy"] * 100, metrics["macro_f1"])

    csv_file.close()

    final_metrics = evaluate(model, test_loader, device, verbose=True)
    log.info("Centralized Best: %.2f%% | Final: %.2f%%",
             best_acc * 100, final_metrics["accuracy"] * 100)
    return final_metrics

def generate_plots() -> None:
    """Generate all benchmark plots from CSV logs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_style("whitegrid")
        plt.rcParams.update({"font.size": 12, "figure.dpi": 150})
    except ImportError:
        log.warning("matplotlib/seaborn not available, skipping plots.")
        return

    plots_dir = cfg.BENCHMARK_PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)

    fl_log = cfg.FL_LOG_PATH
    if fl_log.exists():
        log.info("Generating FL convergence plot...")
        rows = list(csv.DictReader(open(fl_log)))
        rounds = [int(r["round"]) for r in rows]
        accs = [float(r["val_accuracy"]) * 100 for r in rows]
        f1s = [float(r["macro_f1"]) for r in rows]
        losses = [float(r["train_loss"]) for r in rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("FL-IDS Federation Convergence (FedAvg, 50 Rounds)", fontweight="bold")

        ax1.plot(rounds, accs, "b-o", markersize=3, label="Test Accuracy (%)")
        ax1.set_xlabel("Round"); ax1.set_ylabel("Accuracy (%)")
        ax1.set_title("Global Test Accuracy")
        ax1.legend(); ax1.grid(True, alpha=0.3)

        ax2.plot(rounds, losses, "r-s", markersize=3, label="Avg Train Loss")
        ax2r = ax2.twinx()
        ax2r.plot(rounds, f1s, "g-^", markersize=3, label="Macro F1")
        ax2.set_xlabel("Round"); ax2.set_ylabel("Loss", color="red")
        ax2r.set_ylabel("Macro F1", color="green")
        ax2.set_title("Training Loss & Macro F1")
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2)

        plt.tight_layout()
        plt.savefig(plots_dir / "fl_convergence.png", bbox_inches="tight")
        plt.close()
        log.info("  Saved: fl_convergence.png")

    cent_log = cfg.BENCHMARK_LOGS_DIR / "centralized_training.csv"
    if cent_log.exists() and fl_log.exists():
        log.info("Generating centralized vs FL comparison...")
        cent_rows = list(csv.DictReader(open(cent_log)))
        fl_rows = list(csv.DictReader(open(fl_log)))

        fig, ax = plt.subplots(figsize=(10, 6))
        cent_accs = [float(r["val_accuracy"]) * 100 for r in cent_rows]
        fl_accs = [float(r["val_accuracy"]) * 100 for r in fl_rows]

        ax.plot(range(1, len(cent_accs) + 1), cent_accs, "g-o",
                markersize=3, label="Centralized", linewidth=2)
        ax.plot(range(1, len(fl_accs) + 1), fl_accs, "b-s",
                markersize=3, label="Federated (FedAvg)", linewidth=2)

        ax.set_xlabel("Epoch / Round")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Centralized vs Federated Learning Convergence")
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / "centralized_vs_fl.png", bbox_inches="tight")
        plt.close()
        log.info("  Saved: centralized_vs_fl.png")

    dp_log = cfg.BENCHMARK_LOGS_DIR / "dp_sweep.csv"
    if dp_log.exists():
        log.info("Generating DP privacy-utility plot...")
        rows = list(csv.DictReader(open(dp_log)))

        eps_targets = sorted(set(float(r["epsilon_target"]) for r in rows))
        final_accs = []
        for et in eps_targets:
            et_rows = [r for r in rows if float(r["epsilon_target"]) == et]
            final_accs.append(float(et_rows[-1]["val_accuracy"]) * 100)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(range(len(eps_targets)), final_accs, color=["#e74c3c", "#f39c12", "#2ecc71", "#3498db"])
        ax.set_xticks(range(len(eps_targets)))
        ax.set_xticklabels([f"ε={e}" for e in eps_targets])
        ax.set_ylabel("Final Test Accuracy (%)")
        ax.set_title("Privacy-Utility Tradeoff (DP-SGD)")
        ax.set_ylim(0, 100)
        for i, v in enumerate(final_accs):
            ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
        plt.tight_layout()
        plt.savefig(plots_dir / "dp_tradeoff.png", bbox_inches="tight")
        plt.close()
        log.info("  Saved: dp_tradeoff.png")

    byz_log = cfg.BENCHMARK_LOGS_DIR / "byzantine_results.csv"
    if byz_log.exists():
        log.info("Generating Byzantine resilience plot...")
        rows = list(csv.DictReader(open(byz_log)))
        experiments = sorted(set(r["experiment"] for r in rows))
        colors = {"FedAvg_NoAttack": "#2ecc71", "FedAvg_SignFlip": "#e74c3c", "Median_SignFlip": "#3498db"}
        labels = {"FedAvg_NoAttack": "FedAvg (Clean)", "FedAvg_SignFlip": "FedAvg (Attacked)", "Median_SignFlip": "Median (Attacked)"}

        fig, ax = plt.subplots(figsize=(10, 6))
        for exp in experiments:
            exp_rows = [r for r in rows if r["experiment"] == exp]
            rounds = [int(r["round"]) for r in exp_rows]
            accs = [float(r["accuracy"]) * 100 for r in exp_rows]
            ax.plot(rounds, accs, "-o", markersize=4, linewidth=2,
                    color=colors.get(exp, "gray"), label=labels.get(exp, exp))

        ax.set_xlabel("Round")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Byzantine Attack Resilience: FedAvg vs Coordinate Median")
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / "byzantine_resilience.png", bbox_inches="tight")
        plt.close()
        log.info("  Saved: byzantine_resilience.png")

    ckpt_path = ROOT / "models" / "global_best.pt"
    if ckpt_path.exists():
        log.info("Generating confusion matrix...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        input_dim = ckpt["input_dim"]
        num_classes = ckpt["num_classes"]

        model = build_model(input_dim, num_classes).to(device)
        model.load_state_dict(ckpt["state_dict"])

        test_loader = load_global_test_dataloader(batch_size=512)
        metrics = evaluate(model, test_loader, device, verbose=False)
        cm = metrics["confusion_matrix"]

        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        CLASS_NAMES = [
            "BENIGN", "Bot", "DDoS", "DoS_Hulk", "DoS_SlowHTTPTest",
            "FTP_Patator", "PortScan", "SSH_Patator", "Web_Attack",
        ]
        if len(CLASS_NAMES) != num_classes:
            CLASS_NAMES = [f"Class_{i}" for i in range(num_classes)]

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"FL-IDS Confusion Matrix (Acc: {metrics['accuracy']*100:.1f}%)")
        plt.colorbar(im, ax=ax, label="Recall")

        for i in range(num_classes):
            for j in range(num_classes):
                val = cm_norm[i, j]
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color=color, fontsize=8)

        plt.tight_layout()
        plt.savefig(plots_dir / "confusion_matrix.png", bbox_inches="tight")
        plt.close()
        log.info("  Saved: confusion_matrix.png")

    log.info("All plots generated in %s", plots_dir)

def generate_report() -> None:
    """Generate the final benchmark report in Markdown."""
    report_path = cfg.BENCHMARK_RESULTS_DIR / "benchmark_report.md"

    lines = [
        "# FL-IDS Benchmark Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. System Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Dataset | CIC-IDS2017 (network_traffic.csv) |",
        f"| Features | 1505 (payload bytes + meta) |",
        f"| Classes | 9 |",
        f"| FL Clients | {cfg.NUM_CLIENTS} |",
        f"| Client Fraction | {cfg.CLIENT_FRACTION} |",
        f"| Rounds | {cfg.NUM_ROUNDS} |",
        f"| Local Epochs | {cfg.LOCAL_EPOCHS} |",
        f"| Aggregation | FedAvg |",
        f"| Non-IID | Dirichlet α={cfg.DIRICHLET_ALPHA} |",
        f"| Model | IDSNet (256→128→64) |",
        f"| Optimizer | Adam (lr={cfg.LEARNING_RATE}) |",
        "",
    ]

    fl_log = cfg.FL_LOG_PATH
    if fl_log.exists():
        rows = list(csv.DictReader(open(fl_log)))
        if rows:
            final = rows[-1]
            best_acc = max(float(r["val_accuracy"]) for r in rows)
            lines += [
                "## 2. Federated Learning Results (Phase 3)",
                "",
                "| Metric | Value |",
                "|---|---|",
                f"| Final Accuracy | {float(final['val_accuracy'])*100:.2f}% |",
                f"| Best Accuracy | {best_acc*100:.2f}% |",
                f"| Final Macro F1 | {final['macro_f1']} |",
                f"| Total Comm Cost | {final['comm_cost_mb_cumulative']} MB |",
                "",
            ]

    cent_log = cfg.BENCHMARK_LOGS_DIR / "centralized_training.csv"
    if cent_log.exists():
        rows = list(csv.DictReader(open(cent_log)))
        if rows:
            best_acc = max(float(r["val_accuracy"]) for r in rows)
            lines += [
                "## 3. Centralized Baseline",
                "",
                f"| Best Accuracy | {best_acc*100:.2f}% |",
                f"| Epochs | {cfg.CENTRALIZED_EPOCHS} |",
                "",
            ]

    dp_log = cfg.BENCHMARK_LOGS_DIR / "dp_sweep.csv"
    if dp_log.exists():
        rows = list(csv.DictReader(open(dp_log)))
        if rows:
            eps_targets = sorted(set(float(r["epsilon_target"]) for r in rows))
            lines += [
                "## 4. Privacy-Utility Tradeoff (Phase 4)",
                "",
                "| ε Target | Final Accuracy |",
                "|---|---|",
            ]
            for et in eps_targets:
                et_rows = [r for r in rows if float(r["epsilon_target"]) == et]
                final_acc = float(et_rows[-1]["val_accuracy"]) * 100
                lines.append(f"| {et} | {final_acc:.2f}% |")
            lines.append("")

    byz_log = cfg.BENCHMARK_LOGS_DIR / "byzantine_results.csv"
    if byz_log.exists():
        rows = list(csv.DictReader(open(byz_log)))
        if rows:
            experiments = sorted(set(r["experiment"] for r in rows))
            lines += [
                "## 5. Byzantine Resilience (Phase 5)",
                "",
                "| Experiment | Final Accuracy | Best Accuracy |",
                "|---|---|---|",
            ]
            for exp in experiments:
                exp_rows = [r for r in rows if r["experiment"] == exp]
                final_acc = float(exp_rows[-1]["accuracy"]) * 100
                best_acc = max(float(r["accuracy"]) for r in exp_rows) * 100
                lines.append(f"| {exp} | {final_acc:.2f}% | {best_acc:.2f}% |")
            lines.append("")

    lines += [
        "## 6. Visualizations",
        "",
        "All plots saved in `benchmark/plots/`:",
        "",
        "- `fl_convergence.png` — Accuracy & F1 convergence over 50 rounds",
        "- `centralized_vs_fl.png` — Centralized upper-bound comparison",
        "- `dp_tradeoff.png` — Privacy-utility tradeoff bar chart",
        "- `byzantine_resilience.png` — Attack resilience comparison",
        "- `confusion_matrix.png` — Per-class confusion matrix",
        "- `data_distribution.png` — Non-IID data distribution across clients",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    log.info("Benchmark report saved: %s", report_path)

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Phase 6: Full Benchmark Suite")
    log.info("Device: %s", device)

    train_centralized_baseline(device)

    generate_plots()

    generate_report()

    log.info("\n%s\n  PHASE 6 COMPLETE — All benchmarks, plots, and reports generated.\n%s",
             "=" * 60, "=" * 60)

if __name__ == "__main__":
    main()
