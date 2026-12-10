"""
scripts/run_phase_b_experiments.py — Phase B: Preprocessing, Leakage, and
Temporal vs Stratified Split Validation Experiments.

Evaluates 5 controlled preprocessing/leakage variants on GPU (FedAvg, 5 rounds,
1 local epoch, Seed 42, full participation):
  1. Stratified_AllFeatures   (1,505 features: canonical 72/8/20 split)
  2. Stratified_NoTTL         (1,504 features: drops testbed shortcut `ttl`)
  3. Stratified_PayloadOnly   (1,502 features: drops `ttl`, `total_len`, `t_delta`)
  4. Deduplicated_Stratified  (1,505 features: drops 646,839 exact duplicate rows)
  5. BlockTemporal_AllFeatures(1,505 features: chronological 72/8/20 block split)
"""
from __future__ import annotations

import copy
import csv
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from data_loader import (
    run_pipeline,
    load_client_dataloader,
    load_client_val_dataloader,
    load_global_test_dataloader,
    get_num_features,
    get_num_classes,
)
from models.net import build_model
from client.client import train_client
from server.aggregator import aggregate
from evaluation.metrics import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _eval_quick_fl(
    part_dir: Path,
    drop_feature_names: Optional[List[str]] = None,
    feature_names: Optional[List[str]] = None,
    rounds: int = 5,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    keep_mask = None
    if drop_feature_names and feature_names:
        drop_set = set(drop_feature_names)
        keep_mask = np.array([f not in drop_set for f in feature_names], dtype=bool)
        input_dim = int(keep_mask.sum())
    else:
        input_dim = get_num_features(part_dir)

    num_classes = get_num_classes(part_dir)

    def _make_loader(npz_path: Path, shuffle: bool) -> DataLoader:
        d = np.load(npz_path)
        X = d["X"][:, keep_mask] if keep_mask is not None else d["X"]
        y = d["y"]
        ds = TensorDataset(
            torch.from_numpy(X.astype(np.float32)),
            torch.from_numpy(y.astype(np.int64)),
        )
        return DataLoader(ds, batch_size=1024, shuffle=shuffle,
                          num_workers=0, pin_memory=torch.cuda.is_available())

    client_loaders = {
        cid: _make_loader(part_dir / f"client_{cid}.npz", shuffle=True)
        for cid in range(cfg.NUM_CLIENTS)
    }
    client_val_loaders = {
        cid: _make_loader(part_dir / f"client_{cid}_val.npz", shuffle=False)
        for cid in range(cfg.NUM_CLIENTS)
    }
    test_loader = _make_loader(part_dir / "test_global.npz", shuffle=False)

    global_model = build_model(input_dim, num_classes, use_groupnorm=False).to(device)
    global_state = copy.deepcopy(global_model.state_dict())

    best_val_f1 = -1.0
    best_state = copy.deepcopy(global_state)
    t0 = time.perf_counter()

    for rnd in range(1, rounds + 1):
        updates = []
        for cid in range(cfg.NUM_CLIENTS):
            sd, _, n = train_client(
                client_id=cid,
                global_state_dict=copy.deepcopy(global_state),
                dataloader=client_loaders[cid],
                device=device,
                num_classes=num_classes,
                use_dp=False,
                use_groupnorm=False,
                local_epochs=1,
                lr=cfg.LEARNING_RATE,
            )
            updates.append((sd, n))
        global_state = aggregate(updates, strategy="fedavg")
        global_model.load_state_dict(global_state, strict=True)

        # Federated local validation: aggregate confusion matrices across clients (no raw val shared)
        total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        for cid in range(cfg.NUM_CLIENTS):
            cm_c = evaluate(global_model, client_val_loaders[cid], device,
                            class_names=cfg.CLASS_NAMES, verbose=False)["confusion_matrix"]
            total_cm += cm_c
        tp = np.diag(total_cm).astype(np.float64)
        fp = total_cm.sum(axis=0) - tp
        fn = total_cm.sum(axis=1) - tp
        denom = 2 * tp + fp + fn
        f1_per_cls = np.where(denom > 0, 2 * tp / denom, 0.0)
        val_macro_f1 = float(np.mean(f1_per_cls))

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_state = copy.deepcopy(global_state)
        log.info("  Rnd %d/%d | Fed Val Macro F1=%.4f", rnd, rounds, val_macro_f1)

    elapsed = time.perf_counter() - t0
    global_model.load_state_dict(best_state, strict=True)
    test_m = evaluate(global_model, test_loader, device, class_names=cfg.CLASS_NAMES, verbose=False)

    return {
        "input_dim": input_dim,
        "val_macro_f1_fed": best_val_f1,
        "test_accuracy": test_m["accuracy"],
        "test_macro_f1": test_m["macro_f1"],
        "test_balanced_accuracy": test_m["balanced_accuracy"],
        "test_mcc": test_m["mcc"],
        "test_binary_fpr": test_m["binary_fpr"],
        "test_binary_fnr": test_m["binary_fnr"],
        "test_binary_dr": test_m["binary_dr"],
        "time_s": elapsed,
    }


def main() -> None:
    tmp_root = cfg.ROOT / "data" / "phase_b_ablations"
    tmp_root.mkdir(parents=True, exist_ok=True)

    out_csv = cfg.BENCHMARK_LOGS_DIR / "phase_b_ablation.csv"
    fieldnames = [
        "variant", "split_mode", "deduplicated", "excluded_features",
        "active_rows", "feature_dim", "val_macro_f1_fed",
        "test_accuracy", "test_macro_f1", "test_balanced_accuracy",
        "test_mcc", "test_binary_fpr", "test_binary_fnr", "test_binary_dr", "time_s",
    ]
    csv_f = open(out_csv, "w", newline="")
    writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
    writer.writeheader()

    def _write_row(name, meta, res, excl):
        writer.writerow({
            "variant": name,
            "split_mode": meta["split_mode"],
            "deduplicated": meta["deduplicate"],
            "excluded_features": ";".join(excl) or "none",
            "active_rows": meta["pass1_stats"]["valid_rows_after_dedup"],
            "feature_dim": res["input_dim"],
            "val_macro_f1_fed": f"{res['val_macro_f1_fed']:.4f}",
            "test_accuracy": f"{res['test_accuracy']:.4f}",
            "test_macro_f1": f"{res['test_macro_f1']:.4f}",
            "test_balanced_accuracy": f"{res['test_balanced_accuracy']:.4f}",
            "test_mcc": f"{res['test_mcc']:.4f}",
            "test_binary_fpr": f"{res['test_binary_fpr']:.4f}",
            "test_binary_fnr": f"{res['test_binary_fnr']:.4f}",
            "test_binary_dr": f"{res['test_binary_dr']:.4f}",
            "time_s": f"{res['time_s']:.2f}",
        })
        csv_f.flush()

    log.info("=== [1/5] Canonical Stratified Split (with Federated Local Val & Scaler) ===")
    meta_base = run_pipeline(
        out_dir=cfg.DATA_PARTITIONS_DIR,
        split_mode="stratified",
        deduplicate=False,
        exclude_features=None,
        compress=True,
    )
    feat_names = meta_base["feature_names"]
    res_base = _eval_quick_fl(cfg.DATA_PARTITIONS_DIR, rounds=5)
    _write_row("Stratified_AllFeatures", meta_base, res_base, [])

    log.info("=== [2/5] Stratified_NoTTL (Header Shortcut Ablation) ===")
    res_nottl = _eval_quick_fl(
        cfg.DATA_PARTITIONS_DIR,
        drop_feature_names=["ttl"],
        feature_names=feat_names,
        rounds=5,
    )
    _write_row("Stratified_NoTTL", meta_base, res_nottl, ["ttl"])

    log.info("=== [3/5] Stratified_PayloadOnly (Payload + Protocol Only) ===")
    res_payload = _eval_quick_fl(
        cfg.DATA_PARTITIONS_DIR,
        drop_feature_names=["ttl", "total_len", "t_delta"],
        feature_names=feat_names,
        rounds=5,
    )
    _write_row("Stratified_PayloadOnly", meta_base, res_payload, ["ttl", "total_len", "t_delta"])

    for idx, (name, smode, dedup) in enumerate([
        ("Deduplicated_Stratified", "stratified", True),
        ("BlockTemporal_AllFeatures", "block_temporal", False),
    ], start=4):
        log.info("=== [%d/5] %s ===", idx, name)
        pdir = tmp_root / name
        meta = run_pipeline(
            out_dir=pdir,
            split_mode=smode,
            deduplicate=dedup,
            exclude_features=None,
            plot_path=cfg.BENCHMARK_PLOTS_DIR / f"dist_{name}.png",
            compress=False,
        )
        res = _eval_quick_fl(pdir, rounds=5)
        _write_row(name, meta, res, [])
        for npz_f in pdir.glob("*.npz"):
            npz_f.unlink()

    csv_f.close()
    log.info("Phase B ablation results saved -> %s", out_csv)


if __name__ == "__main__":
    main()
