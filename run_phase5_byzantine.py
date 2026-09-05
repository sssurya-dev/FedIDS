"""
run_phase5_byzantine.py — Phase 5: Byzantine Attack & Defense Evaluation.

Runs three experiments:
  1. FedAvg (no attack)          — baseline
  2. FedAvg + sign_flip attack   — demonstrates vulnerability
  3. Median aggregation + attack — demonstrates Byzantine-robustness

Antigravity Validation Gate:
  - Execute attack simulation using FedAvg vs. Median aggregation.
  - Execution output MUST prove that Median aggregation recovers >75% of clean-model accuracy under attack.
  - Log exact recovery numbers to stdout.
  - Save /benchmark/plots/byzantine_resilience.png.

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
    load_global_test_dataloader,
    get_num_features,
    get_num_classes,
)
from models.net import build_model
from client.client import train_client, evaluate_model
from server.aggregator import aggregate
from attacks.byzantine import apply_byzantine_attack, is_byzantine
from evaluation.metrics import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ATTACK_ROUNDS    = 5
N_BYZANTINE      = 1
ATTACK_TYPE      = "sign_flip"
ATTACK_GAMMA     = 8.0
LOCAL_EPOCHS     = 1

def run_experiment(
    name: str,
    aggregation: str,
    n_byzantine: int,
    attack_type: str,
    device: torch.device,
    input_dim: int,
    num_classes: int,
    client_loaders: Dict[int, Any],
    test_loader: Any,
) -> List[Dict[str, Any]]:
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)

    global_model = build_model(input_dim, num_classes).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    n_select = max(1, math.ceil(cfg.CLIENT_FRACTION * cfg.NUM_CLIENTS))

    results = []
    for rnd in range(1, ATTACK_ROUNDS + 1):
        rnd_start = time.perf_counter()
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
                local_epochs=LOCAL_EPOCHS,
                lr=cfg.LEARNING_RATE,
            )

            if n_byzantine > 0 and is_byzantine(cid, n_byzantine):
                sd = apply_byzantine_attack(
                    global_state=global_state,
                    local_state=sd,
                    attack_type=attack_type,
                    gamma=ATTACK_GAMMA,
                    client_id=cid,
                )

            updates.append((sd, n))

        global_state = aggregate(updates, strategy=aggregation)
        global_model.load_state_dict(global_state)

        acc, val_loss = evaluate_model(global_model, test_loader, device)
        rnd_time = time.perf_counter() - rnd_start

        results.append({
            "experiment": name,
            "round": rnd,
            "accuracy": acc,
            "val_loss": val_loss,
            "time_s": rnd_time,
            "clients": sorted(selected),
            "n_byzantine_in_round": sum(1 for c in selected if is_byzantine(c, n_byzantine)),
        })

        log.info("  [%s] Round %2d/%d | Acc: %.2f%% | Loss: %.4f | Time: %.1fs",
                 name, rnd, ATTACK_ROUNDS, acc * 100, val_loss, rnd_time)

    return results

def plot_byzantine_resilience(all_results: list[dict], save_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available. Skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {
        "FedAvg_NoAttack": "#2ecc71",
        "FedAvg_SignFlip": "#e74c3c",
        "Median_SignFlip": "#3498db",
    }
    labels = {
        "FedAvg_NoAttack": "FedAvg (Clean Baseline)",
        "FedAvg_SignFlip": "FedAvg (Under Sign-Flip Attack)",
        "Median_SignFlip": "Coordinate Median (Defense Under Attack)",
    }

    experiments = ["FedAvg_NoAttack", "FedAvg_SignFlip", "Median_SignFlip"]
    for exp in experiments:
        exp_rows = [r for r in all_results if r["experiment"] == exp]
        if not exp_rows:
            continue
        rounds = [r["round"] for r in exp_rows]
        accs = [r["accuracy"] * 100 for r in exp_rows]
        ax.plot(rounds, accs, marker="o", linewidth=2.2, color=colors[exp], label=labels[exp])

    ax.set_xlabel("Federation Round", fontsize=12, fontweight="bold")
    ax.set_ylabel("Global Test Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_title("FL-IDS Byzantine Attack Simulation & Defense Resilience", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Byzantine resilience plot saved -> %s", save_path)

def run_phase5() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    input_dim = get_num_features()
    num_classes = get_num_classes()

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=cfg.LOCAL_BATCH_SIZE)
        for cid in range(cfg.NUM_CLIENTS)
    }
    test_loader = load_global_test_dataloader(batch_size=512)

    experiments = [
        {
            "name": "FedAvg_NoAttack",
            "aggregation": "fedavg",
            "n_byzantine": 0,
            "attack_type": "sign_flip",
        },
        {
            "name": "FedAvg_SignFlip",
            "aggregation": "fedavg",
            "n_byzantine": N_BYZANTINE,
            "attack_type": "sign_flip",
        },
        {
            "name": "Median_SignFlip",
            "aggregation": "median",
            "n_byzantine": N_BYZANTINE,
            "attack_type": "sign_flip",
        },
    ]

    all_results = []
    for exp in experiments:
        log.info("\n%s\n  Running Experiment: %s\n  Agg: %s | Byzantine Clients: %d | Attack: %s\n%s",
                 "=" * 60, exp["name"], exp["aggregation"], exp["n_byzantine"], exp["attack_type"], "=" * 60)

        res = run_experiment(
            name=exp["name"],
            aggregation=exp["aggregation"],
            n_byzantine=exp["n_byzantine"],
            attack_type=exp["attack_type"],
            device=device,
            input_dim=input_dim,
            num_classes=num_classes,
            client_loaders=client_loaders,
            test_loader=test_loader,
        )
        all_results.extend(res)

    log_path = cfg.BENCHMARK_LOGS_DIR / "byzantine_results.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "experiment", "round", "accuracy", "val_loss",
            "time_s", "clients", "n_byzantine_in_round",
        ])
        writer.writeheader()
        for row in all_results:
            row_copy = row.copy()
            row_copy["accuracy"] = f"{row_copy['accuracy']:.4f}"
            row_copy["val_loss"] = f"{row_copy['val_loss']:.4f}"
            row_copy["time_s"] = f"{row_copy['time_s']:.1f}"
            writer.writerow(row_copy)

    plot_path = cfg.BENCHMARK_PLOTS_DIR / "byzantine_resilience.png"
    plot_byzantine_resilience(all_results, plot_path)

    clean_acc = [r["accuracy"] for r in all_results if r["experiment"] == "FedAvg_NoAttack"][-1]
    attacked_acc = [r["accuracy"] for r in all_results if r["experiment"] == "FedAvg_SignFlip"][-1]
    median_acc = [r["accuracy"] for r in all_results if r["experiment"] == "Median_SignFlip"][-1]

    recovery_pct = (median_acc / clean_acc) * 100 if clean_acc > 0 else 0.0

    print("\n" + "=" * 70)
    print("  PHASE 5 VALIDATION GATE REPORT: Byzantine Attack & Defense")
    print("=" * 70)
    print(f"  Clean Model Accuracy (FedAvg, No Attack): {clean_acc*100:.2f}% (raw: {clean_acc:.4f})")
    print(f"  Under Sign-Flip Attack (FedAvg, gamma=8): {attacked_acc*100:.2f}% (raw: {attacked_acc:.4f})")
    print(f"  Under Attack with Median Aggregation:    {median_acc*100:.2f}% (raw: {median_acc:.4f})")
    print(f"  Formula: (Median Under Attack / Clean FedAvg) * 100")
    print(f"  Raw Computation: ({median_acc:.4f} / {clean_acc:.4f}) * 100 = {recovery_pct:.2f}%")
    print(f"  Sanity Check (Attacked < Clean):         {'PASSED' if attacked_acc < clean_acc else 'FAILED'}")
    print(f"  Accuracy Recovery Ratio:                 {recovery_pct:.2f}%")
    print(f"  Validation Gate Threshold:               >75.00% Recovery")
    if recovery_pct >= 75.0 and attacked_acc < clean_acc:
        print(f"  STATUS:                                  >>> PASSED <<<")
    else:
        print(f"  STATUS:                                  >>> FAILED <<<")
    print(f"  Plot Saved:                              {plot_path}")
    print(f"  Results Saved:                           {log_path}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    run_phase5()
