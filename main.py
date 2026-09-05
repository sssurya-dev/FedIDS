"""
main.py — FL-IDS Federation Orchestrator.

Runs the full Federated Learning loop:
  1. Initialise global model on the server.
  2. For each round R:
       a. Sample C fraction of clients.
       b. Broadcast global weights to selected clients.
       c. Each client runs local training (E epochs).
       d. Server aggregates updates via FedAvg (or Median).
       e. Evaluate global model on held-out test set.
       f. Log round metrics to CSV.
  3. Save final global model checkpoint.

Usage:
    python main.py                        # standard FL run
    python main.py --aggregation median   # Byzantine-robust
    python main.py --use-dp               # with DP-SGD
    python main.py --rounds 10            # quick test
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
from typing import List

import torch
import numpy as np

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
from evaluation.metrics import evaluate, model_size_mb, total_comm_cost_mb, Timer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FL-IDS Federation Loop")
    p.add_argument("--rounds",       type=int,   default=cfg.NUM_ROUNDS)
    p.add_argument("--clients",      type=int,   default=cfg.NUM_CLIENTS)
    p.add_argument("--fraction",     type=float, default=cfg.CLIENT_FRACTION)
    p.add_argument("--local-epochs", type=int,   default=cfg.LOCAL_EPOCHS)
    p.add_argument("--lr",           type=float, default=cfg.LEARNING_RATE)
    p.add_argument("--aggregation",  type=str,   default=cfg.AGGREGATION,
                   choices=["fedavg", "median"])
    p.add_argument("--use-dp",       action="store_true", default=cfg.USE_DP)
    p.add_argument("--seed",         type=int,   default=cfg.RANDOM_SEED)
    p.add_argument("--log-path",     type=Path,  default=cfg.FL_LOG_PATH)
    return p.parse_args()

def run_federation(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        log.info("GPU: %s | VRAM: %.1f GB",
                 torch.cuda.get_device_name(0),
                 torch.cuda.get_device_properties(0).total_memory / 1e9)

    input_dim   = get_num_features()
    num_classes = get_num_classes()
    log.info("Input dim: %d | Classes: %d", input_dim, num_classes)

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=cfg.LOCAL_BATCH_SIZE)
        for cid in range(args.clients)
    }
    test_loader = load_global_test_dataloader(batch_size=512)

    global_model = build_model(input_dim, num_classes).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    model_mb = model_size_mb(global_state)
    log.info("Model size: %.2f MB | Params: %s",
             model_mb, f"{global_model.count_parameters():,}")

    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = open(args.log_path, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "round", "n_clients_selected", "aggregation",
        "train_loss_avg", "val_accuracy", "macro_f1",
        "macro_precision", "macro_recall",
        "round_time_s", "comm_cost_mb_cumulative",
    ])
    writer.writeheader()

    log.info(
        "\n%s\n  FL-IDS FEDERATION START\n"
        "  Rounds=%d | Clients=%d | Fraction=%.1f | Agg=%s | DP=%s\n%s",
        "=" * 60, args.rounds, args.clients, args.fraction,
        args.aggregation, args.use_dp, "=" * 60,
    )

    n_select = max(1, math.ceil(args.fraction * args.clients))
    cumulative_comm_mb = 0.0
    best_accuracy = 0.0

    for rnd in range(1, args.rounds + 1):
        round_start = time.perf_counter()

        selected_ids: List[int] = random.sample(
            range(args.clients), k=n_select
        )

        updates = []
        round_losses = []
        for cid in selected_ids:
            result = train_client(
                client_id=cid,
                global_state_dict=copy.deepcopy(global_state),
                dataloader=client_loaders[cid],
                device=device,
                num_classes=num_classes,
                use_dp=args.use_dp,
                local_epochs=args.local_epochs,
                lr=args.lr,
            )
            if args.use_dp:
                state_dict, loss, n_samples, epsilon = result
                log.debug("  Client %d | loss=%.4f | eps=%.3f", cid, loss, epsilon)
            else:
                state_dict, loss, n_samples = result
            updates.append((state_dict, n_samples))
            round_losses.append(loss)

        global_state = aggregate(updates, strategy=args.aggregation)
        global_model.load_state_dict(global_state)

        comm_this_round = 2.0 * model_mb * n_select
        cumulative_comm_mb += comm_this_round

        metrics = evaluate(
            global_model, test_loader, device, verbose=False
        )

        round_time = time.perf_counter() - round_start
        avg_loss   = float(np.mean(round_losses))

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            ckpt_path = ROOT / "models" / "global_best.pt"
            torch.save({
                "round": rnd,
                "state_dict": global_state,
                "accuracy": best_accuracy,
                "input_dim": input_dim,
                "num_classes": num_classes,
            }, ckpt_path)

        row = {
            "round":                   rnd,
            "n_clients_selected":      n_select,
            "aggregation":             args.aggregation,
            "train_loss_avg":          f"{avg_loss:.4f}",
            "val_accuracy":            f"{metrics['accuracy']:.4f}",
            "macro_f1":                f"{metrics['macro_f1']:.4f}",
            "macro_precision":         f"{metrics['macro_precision']:.4f}",
            "macro_recall":            f"{metrics['macro_recall']:.4f}",
            "round_time_s":            f"{round_time:.1f}",
            "comm_cost_mb_cumulative": f"{cumulative_comm_mb:.2f}",
        }
        writer.writerow(row)
        csv_file.flush()

        if rnd % cfg.LOG_EVERY_N_ROUNDS == 0:
            log.info(
                "Round %3d/%d | Clients: %s | Loss: %.4f | "
                "Acc: %.2f%% | F1: %.4f | Time: %.1fs | Comm: %.1fMB",
                rnd, args.rounds,
                sorted(selected_ids),
                avg_loss,
                metrics["accuracy"] * 100,
                metrics["macro_f1"],
                round_time,
                cumulative_comm_mb,
            )

    csv_file.close()
    log.info("\n%s\n  FEDERATION COMPLETE", "=" * 60)
    log.info("  Best accuracy : %.2f%%", best_accuracy * 100)
    log.info("  Total comm    : %.2f MB", cumulative_comm_mb)
    log.info("  Log saved     : %s", args.log_path)
    log.info("  Best ckpt     : %s", ROOT / "models" / "global_best.pt")
    log.info("%s", "=" * 60)

    final_metrics = evaluate(global_model, test_loader, device, verbose=True)
    log.info("Final Macro F1: %.4f | Weighted F1: %.4f",
             final_metrics["macro_f1"], final_metrics["weighted_f1"])

if __name__ == "__main__":
    args = parse_args()
    run_federation(args)
