"""
main.py — FL-IDS Federation Orchestrator.

BUG-2 FIX: Validation split enforced.
  - val_loader is loaded from val_global.npz.
  - Best checkpoint is selected on VALIDATION Macro F1 (not test accuracy).
  - Test set is evaluated ONCE at the very end after all rounds complete.

BUG-3 FIX: Cumulative DP accounting.
  - Per-client CumulativeRDPAccountant persists across rounds.
  - Reported epsilon is the TRUE composed budget across all FL rounds.

Usage:
    python main.py                          # standard FL run
    python main.py --aggregation median     # Byzantine-robust
    python main.py --use-dp                 # with DP-SGD (GroupNorm auto-enabled)
    python main.py --rounds 10              # quick test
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
from typing import Dict, List

import torch
import numpy as np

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
from client.client import train_client, evaluate_model
from server.aggregator import aggregate
from evaluation.metrics import evaluate, model_size_mb, Timer
from privacy.dp_mechanism import CumulativeRDPAccountant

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
    p.add_argument("--batch-size",   type=int,   default=cfg.LOCAL_BATCH_SIZE)
    p.add_argument("--lr",           type=float, default=cfg.LEARNING_RATE)
    p.add_argument("--mu",           type=float, default=0.0,
                   help="FedProx proximal regularization parameter (0.0 = FedAvg)")
    p.add_argument("--loss-type",    type=str,   default="ce",
                   choices=["ce", "weighted_ce", "focal"],
                   help="Loss function: ce (standard) | weighted_ce | focal")
    p.add_argument("--aggregation",  type=str,   default=cfg.AGGREGATION,
                   choices=["fedavg", "median", "trimmed_mean", "krum", "multi_krum"])
    p.add_argument("--use-dp",       action="store_true", default=cfg.USE_DP)
    p.add_argument("--noise-mult",   type=float, default=cfg.DP_NOISE_MULTIPLIER,
                   help="DP noise multiplier σ (overrides config)")
    p.add_argument("--clip-norm",    type=float, default=cfg.DP_MAX_GRAD_NORM,
                   help="DP per-sample gradient clip norm C")
    p.add_argument("--seed",         type=int,   default=cfg.RANDOM_SEED)
    p.add_argument("--log-path",     type=Path,  default=cfg.FL_LOG_PATH)
    p.add_argument("--exp-name",     type=str,   default="fl_run",
                   help="Experiment name used in checkpoint filenames")
    return p.parse_args()


def run_federation(args: argparse.Namespace) -> None:
    # ---- Reproducibility -------------------------------------------------
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        log.info(
            "GPU: %s | VRAM: %.1f GB",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory / 1e9,
        )

    # ---- Data ------------------------------------------------------------
    input_dim   = get_num_features()
    num_classes = get_num_classes()
    log.info("Input dim: %d | Classes: %d", input_dim, num_classes)

    client_loaders = {
        cid: load_client_dataloader(cid, batch_size=args.batch_size)
        for cid in range(args.clients)
    }
    # BUG-2 FIX: Separate val_loader for checkpoint selection
    val_loader  = load_val_dataloader(batch_size=512)
    test_loader = load_global_test_dataloader(batch_size=512)

    # ---- Architecture selection (BUG-5 FIX) ------------------------------
    # use_groupnorm must be True when use_dp=True so that the global model
    # and all client models share the same architecture (GroupNorm keys).
    use_groupnorm = args.use_dp and cfg.USE_GROUPNORM_FOR_DP

    global_model = build_model(input_dim, num_classes,
                               use_groupnorm=use_groupnorm).to(device)
    global_state = copy.deepcopy(global_model.state_dict())
    model_mb     = model_size_mb(global_state)
    log.info(
        "Model size: %.2f MB | Params: %s | Norm: %s",
        model_mb,
        f"{global_model.count_parameters():,}",
        "GroupNorm" if use_groupnorm else "BatchNorm1d",
    )

    # ---- Logging ---------------------------------------------------------
    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = open(args.log_path, "w", newline="")
    fieldnames = [
        "round", "n_clients_selected", "aggregation",
        "train_loss_avg",
        "val_accuracy", "val_macro_f1", "val_macro_precision", "val_macro_recall",
        "round_time_s", "comm_cost_mb_cumulative",
    ]
    if args.use_dp:
        fieldnames += ["epsilon_cumulative", "noise_multiplier", "clip_norm"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    # ---- DP accounting (BUG-3 FIX) ---------------------------------------
    # One persistent accountant per client, accumulates across all rounds.
    dp_accountants: Dict[int, CumulativeRDPAccountant] = {}
    if args.use_dp:
        dp_accountants = {cid: CumulativeRDPAccountant()
                          for cid in range(args.clients)}

    log.info(
        "\n%s\n  FL-IDS FEDERATION START\n"
        "  Rounds=%d | Clients=%d | Fraction=%.1f | Agg=%s | DP=%s\n%s",
        "=" * 60, args.rounds, args.clients, args.fraction,
        args.aggregation, args.use_dp, "=" * 60,
    )

    n_select             = max(1, math.ceil(args.fraction * args.clients))
    cumulative_comm_mb   = 0.0
    # BUG-2 FIX: checkpoint selected on VAL Macro F1
    best_val_macro_f1    = -1.0
    ckpt_dir             = cfg.CHECKPOINTS_DIR
    ckpt_path            = ckpt_dir / f"{args.exp_name}_best.pt"

    for rnd in range(1, args.rounds + 1):
        round_start = time.perf_counter()

        selected_ids: List[int] = random.sample(range(args.clients), k=n_select)

        updates      = []
        round_losses = []

        for cid in selected_ids:
            result = train_client(
                client_id=cid,
                global_state_dict=copy.deepcopy(global_state),
                dataloader=client_loaders[cid],
                device=device,
                num_classes=num_classes,
                use_dp=args.use_dp,
                use_groupnorm=use_groupnorm,
                dp_max_grad_norm=args.clip_norm,
                dp_noise_multiplier=args.noise_mult,
                dp_delta=cfg.DP_DELTA,
                local_epochs=args.local_epochs,
                lr=args.lr,
                weight_decay=cfg.WEIGHT_DECAY,
                mu=args.mu,
                loss_type=args.loss_type,
            )

            if args.use_dp:
                state_dict, loss, n_samples, eps_this_round, round_history = result
                # BUG-3 FIX: accumulate history into persistent accountant
                dp_accountants[cid].accumulate(round_history)
                log.debug(
                    "  Client %d | loss=%.4f | round_ε=%.4f", cid, loss, eps_this_round
                )
            else:
                state_dict, loss, n_samples = result

            updates.append((state_dict, n_samples))
            round_losses.append(loss)

        global_state = aggregate(updates, strategy=args.aggregation)
        global_model.load_state_dict(global_state)

        comm_this_round     = 2.0 * model_mb * n_select
        cumulative_comm_mb += comm_this_round

        # BUG-2 FIX: Evaluate on VALIDATION set for checkpoint selection
        val_metrics = evaluate(global_model, val_loader, device, verbose=False)

        round_time = time.perf_counter() - round_start
        avg_loss   = float(np.mean(round_losses))

        # BUG-2 FIX: Checkpoint selected on val Macro F1, NOT test accuracy
        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            torch.save({
                "round":        rnd,
                "state_dict":   global_state,
                "val_macro_f1": best_val_macro_f1,
                "val_accuracy": val_metrics["accuracy"],
                "input_dim":    input_dim,
                "num_classes":  num_classes,
                "use_groupnorm":use_groupnorm,
                "aggregation":  args.aggregation,
                "mu":           args.mu,
                "loss_type":    args.loss_type,
                "use_dp":       args.use_dp,
                "noise_mult":   args.noise_mult if args.use_dp else None,
                "clip_norm":    args.clip_norm   if args.use_dp else None,
                "seed":         args.seed,
            }, ckpt_path)
            log.info("  ★ New best checkpoint saved (val F1=%.4f) → %s",
                     best_val_macro_f1, ckpt_path.name)

        # Compute cumulative epsilon (true composed budget across rounds)
        eps_cumulative = None
        if args.use_dp and dp_accountants:
            # Max epsilon across participating clients this round
            eps_cumulative = max(
                dp_accountants[cid].get_epsilon(delta=cfg.DP_DELTA)[0]
                for cid in selected_ids
                if dp_accountants[cid].total_steps > 0
            )

        row: dict = {
            "round":                   rnd,
            "n_clients_selected":      n_select,
            "aggregation":             args.aggregation,
            "train_loss_avg":          f"{avg_loss:.4f}",
            "val_accuracy":            f"{val_metrics['accuracy']:.4f}",
            "val_macro_f1":            f"{val_metrics['macro_f1']:.4f}",
            "val_macro_precision":     f"{val_metrics['macro_precision']:.4f}",
            "val_macro_recall":        f"{val_metrics['macro_recall']:.4f}",
            "round_time_s":            f"{round_time:.1f}",
            "comm_cost_mb_cumulative": f"{cumulative_comm_mb:.2f}",
        }
        if args.use_dp:
            row["epsilon_cumulative"] = f"{eps_cumulative:.4f}" if eps_cumulative else "N/A"
            row["noise_multiplier"]   = f"{args.noise_mult:.4f}"
            row["clip_norm"]          = f"{args.clip_norm:.4f}"

        writer.writerow(row)
        csv_file.flush()

        if rnd % cfg.LOG_EVERY_N_ROUNDS == 0:
            dp_info = (f" | ε_total={eps_cumulative:.4f}" if eps_cumulative else "")
            log.info(
                "Round %3d/%d | Clients: %s | Loss: %.4f | "
                "Val Acc: %.2f%% | Val F1: %.4f | Time: %.1fs | Comm: %.1fMB%s",
                rnd, args.rounds,
                sorted(selected_ids),
                avg_loss,
                val_metrics["accuracy"] * 100,
                val_metrics["macro_f1"],
                round_time,
                cumulative_comm_mb,
                dp_info,
            )

    csv_file.close()

    # ---- Final evaluation on TEST set (ONCE, after all rounds) -----------
    # BUG-2 FIX: Test set evaluated exactly once here, never during training.
    log.info("\n%s\n  FEDERATION COMPLETE — Final Test Evaluation\n%s",
             "=" * 60, "=" * 60)
    log.info("  Best checkpoint : %s (val F1=%.4f)", ckpt_path.name, best_val_macro_f1)

    # Load best checkpoint for final test evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    final_model = build_model(input_dim, num_classes,
                              use_groupnorm=use_groupnorm).to(device)
    final_model.load_state_dict(ckpt["state_dict"], strict=True)

    final_metrics = evaluate(final_model, test_loader, device, verbose=True)
    log.info(
        "  Test Accuracy    : %.2f%%", final_metrics["accuracy"] * 100
    )
    log.info(
        "  Test Macro F1    : %.4f", final_metrics["macro_f1"]
    )
    log.info(
        "  Test Weighted F1 : %.4f", final_metrics["weighted_f1"]
    )
    log.info("  Total comm cost  : %.2f MB", cumulative_comm_mb)
    log.info("  Log saved        : %s", args.log_path)

    if args.use_dp:
        max_eps = max(
            dp_accountants[cid].get_epsilon(delta=cfg.DP_DELTA)[0]
            for cid in range(args.clients)
            if dp_accountants[cid].total_steps > 0
        )
        log.info(
            "  TRUE cumulative ε: %.4f (δ=%.0e) [record-level DP]",
            max_eps, cfg.DP_DELTA,
        )
        log.info(
            "  DP scope         : RECORD-LEVEL (sample-level). "
            "Individual network flows are protected, NOT client identities."
        )

    log.info("%s", "=" * 60)


if __name__ == "__main__":
    args = parse_args()
    run_federation(args)
