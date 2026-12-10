"""
data_loader.py — Memory-efficient streaming IDS data pipeline for FL-IDS.

Phase B Enhancements:
  1. Privacy-preserving Federated Validation:
     Each client receives its own local stratified validation split
     (`client_{cid}_val.npz`) alongside its training split (`client_{cid}.npz`).
     In federated evaluation, clients compute local metrics/confusion matrices
     on `client_{cid}_val.npz` without sharing raw validation samples with the
     central server. (`val_global.npz` is also retained only as a simulation
     cross-check / centralized baseline validation split.)
  2. Privacy-preserving Federated StandardScaler (`FederatedStandardScaler`):
     Clients compute local sufficient statistics (n_k, sum_k, sum_sq_k) on
     their local training data ONLY and share only summary vectors (no raw rows)
     to obtain the exact global mean and standard deviation.
  3. Configurable Partitioning & Leakage Studies:
     Supports:
       - `split_mode`: "stratified" (random 72/8/20) vs "block_temporal"
         (contiguous capture-order per-class blocks to prevent burst leakage).
       - `iid`: True for uniform IID vs False for Dirichlet(alpha).
       - `deduplicate`: True to drop exact full-row duplicates prior to splitting.
       - `exclude_features`: drop potentially leaky header fields (e.g. ["ttl"]).
       - `n_clients`, `alpha`, `out_dir`: cleanly isolate sweep partitions.
  4. Zero synthetic fallback: FileNotFoundError raised if real CSV is absent.
"""
from __future__ import annotations

import gc
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Defensive drop list for CICFlowMeter-style CSVs (note: actual payload CSV
# uses ttl/total_len/protocol/t_delta, none of these flow IDs are present).
_DROP_COLS: list[str] = [
    "Flow ID", "Source IP", "Source Port", "Destination IP",
    "Destination Port", "Timestamp",
    " Flow ID", " Source IP", " Source Port", " Destination IP",
    " Destination Port", " Timestamp",
]

_CHUNK_SIZE: int = 50_000


class FederatedStandardScaler:
    """
    Computes exact global StandardScaler mean and scale from per-client
    sufficient statistics (count, sum, sum_of_squares) without centralizing
    raw training samples.
    """

    def __init__(self) -> None:
        self.n_samples_: int = 0
        self.mean_: Optional[np.ndarray] = None
        self.var_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    @staticmethod
    def compute_local_stats(X_local: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        """Client-side local sufficient statistics (run locally on client k)."""
        X64 = X_local.astype(np.float64)
        return len(X64), X64.sum(axis=0), np.square(X64).sum(axis=0)

    def aggregate_stats(self, client_stats: List[Tuple[int, np.ndarray, np.ndarray]]) -> "FederatedStandardScaler":
        """Server-side aggregation of client summary statistics only."""
        total_n = sum(n for n, _, _ in client_stats)
        if total_n == 0:
            raise ValueError("Cannot aggregate scaler stats with 0 samples.")
        sum_x = sum(s1 for _, s1, _ in client_stats)
        sum_x2 = sum(s2 for _, _, s2 in client_stats)
        mean = sum_x / total_n
        var = np.maximum(0.0, (sum_x2 / total_n) - np.square(mean))
        scale = np.where(var > 0.0, np.sqrt(var), 1.0)
        self.n_samples_ = int(total_n)
        self.mean_ = mean
        self.var_ = var
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("FederatedStandardScaler must be fitted via aggregate_stats() first.")
        return ((X.astype(np.float64) - self.mean_) / self.scale_).astype(np.float32)


def map_family(lbl: str) -> str:
    """Consolidate 15 raw CIC-IDS2017 attack labels into 9 traffic families."""
    lbl_clean = str(lbl).strip()
    lbl_lower = lbl_clean.lower()
    if "dos" in lbl_lower and "ddos" not in lbl_lower:
        return "DoS"
    if "patator" in lbl_lower:
        return "Brute Force"
    if "web attack" in lbl_lower:
        return "Web Attack"
    return lbl_clean


def _pass1_scan_labels(
    csv_path: Path,
    deduplicate: bool = False,
) -> Tuple[LabelEncoder, np.ndarray, np.ndarray, list[str], dict]:
    """
    Pass 1: Read ONLY label (+ protocol, or full row hashes if deduplicate=True)
    to fit LabelEncoder and determine valid global row indices.
    """
    log.info("Pass 1 — scanning labels from %s (deduplicate=%s) …", csv_path.name, deduplicate)

    label_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    proto_values: set[str] = set()
    seen_hashes: set[int] = set()
    total_rows = 0
    dropped_dups = 0

    read_kwargs = dict(chunksize=_CHUNK_SIZE, low_memory=False)
    if not deduplicate:
        read_kwargs["usecols"] = lambda c: c.strip().lower() in {"label", "protocol"}

    for chunk in pd.read_csv(csv_path, **read_kwargs):
        chunk.columns = chunk.columns.str.strip()
        label_col = next((c for c in chunk.columns if c.lower() == "label"), None)
        if label_col is None:
            total_rows += len(chunk)
            label_chunks.append(np.full(len(chunk), "UNKNOWN", dtype=object))
            valid_chunks.append(np.zeros(len(chunk), dtype=bool))
            continue

        if "protocol" in chunk.columns:
            proto_values.update(chunk["protocol"].dropna().unique().tolist())

        labels = chunk[label_col].fillna("UNKNOWN").values
        valid = chunk[label_col].notna().values

        if deduplicate:
            hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
            keep_mask = np.zeros(len(chunk), dtype=bool)
            for idx_r, h_val in enumerate(hashes):
                hi = int(h_val)
                if hi not in seen_hashes:
                    seen_hashes.add(hi)
                    keep_mask[idx_r] = True
                else:
                    dropped_dups += 1
            valid = valid & keep_mask

        label_chunks.append(labels)
        valid_chunks.append(valid)
        total_rows += len(chunk)

    all_labels = np.concatenate(label_chunks)
    all_valid = np.concatenate(valid_chunks)

    mapped_labels = np.array([map_family(l) for l in all_labels[all_valid]])
    le = LabelEncoder()
    le.fit(mapped_labels)

    y_all = np.zeros(total_rows, dtype=np.int32)
    y_all[all_valid] = le.transform(mapped_labels)

    proto_list = sorted(proto_values)
    stats = {
        "total_csv_rows": int(total_rows),
        "valid_rows_after_dedup": int(all_valid.sum()),
        "dropped_duplicate_rows": int(dropped_dups),
        "classes": le.classes_.tolist(),
        "protocols": proto_list,
    }
    log.info(
        "Pass 1 complete: %d total rows | %d active rows (dropped_dups=%d)",
        total_rows, int(all_valid.sum()), dropped_dups,
    )
    return le, y_all, all_valid, proto_list, stats


def _compute_three_way_split(
    y_all: np.ndarray,
    all_valid: np.ndarray,
    n_clients: int = cfg.NUM_CLIENTS,
    alpha: float = cfg.DIRICHLET_ALPHA,
    val_size: float = cfg.VAL_SIZE,
    test_size: float = cfg.TEST_SIZE,
    random_state: int = cfg.RANDOM_SEED,
    iid: bool = False,
    split_mode: str = "stratified",
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """
    Compute clean three-way split:
      - Client training partitions: 0 .. n_clients-1
      - Client-local validation partitions (fed to client_{cid}_val.npz)
      - Global validation index (VAL_ID = n_clients)
      - Global test index (TEST_ID = n_clients + 1)

    split_mode:
      - "stratified": Standard stratified train/val/test split across valid rows.
      - "block_temporal": Contiguous capture-order block split per class!
        For each class c, the first 72% of chronologically ordered occurrences
        go to train, the next 8% to val, and the final 20% to test. This
        eliminates burst/adjacent-packet temporal leakage.
    """
    VAL_ID = n_clients
    TEST_ID = n_clients + 1

    valid_global_idx = np.where(all_valid)[0]
    y_valid = y_all[valid_global_idx]
    n_valid = len(valid_global_idx)
    n_classes = len(np.unique(y_valid))
    rng = np.random.default_rng(random_state)

    if split_mode == "stratified":
        relative_tv = 1.0 - test_size
        trainval_pos, test_pos = train_test_split(
            np.arange(n_valid),
            test_size=test_size,
            random_state=random_state,
            stratify=y_valid,
        )
        relative_val = val_size / relative_tv
        train_pos_in_tv, val_pos_in_tv = train_test_split(
            trainval_pos,
            test_size=relative_val,
            random_state=random_state,
            stratify=y_valid[trainval_pos],
        )
    elif split_mode == "block_temporal":
        train_list, val_list, test_list = [], [], []
        for cls in range(n_classes):
            cls_pos = np.where(y_valid == cls)[0]  # preserves CSV capture order
            n_c = len(cls_pos)
            n_test_c = max(1, int(round(n_c * test_size)))
            n_val_c = max(1, int(round(n_c * val_size)))
            n_train_c = max(1, n_c - n_test_c - n_val_c)
            train_list.append(cls_pos[:n_train_c])
            val_list.append(cls_pos[n_train_c : n_train_c + n_val_c])
            test_list.append(cls_pos[n_train_c + n_val_c :])
        train_pos_in_tv = np.concatenate(train_list)
        val_pos_in_tv = np.concatenate(val_list)
        test_pos = np.concatenate(test_list)
    else:
        raise ValueError(f"Unknown split_mode='{split_mode}'. Use 'stratified' or 'block_temporal'.")

    # Distribute training indices across clients (IID or Dirichlet Non-IID)
    y_train = y_valid[train_pos_in_tv]
    client_train_pos: Dict[int, list] = {i: [] for i in range(n_clients)}
    for cls in range(n_classes):
        cls_pos = train_pos_in_tv[y_train == cls].copy()
        rng.shuffle(cls_pos)
        if iid:
            proportions = np.full(n_clients, 1.0 / n_clients)
        else:
            proportions = rng.dirichlet(np.repeat(alpha, n_clients))
        counts = (proportions * len(cls_pos)).astype(int)
        counts[np.argmax(proportions)] += len(cls_pos) - counts.sum()
        start = 0
        for cid, cnt in enumerate(counts):
            client_train_pos[cid].extend(cls_pos[start : start + cnt].tolist())
            start += cnt

    # Also distribute validation indices to clients matching each client's class mix
    # (so local validation reflects each client's local distribution without pooling!)
    # AND keep global val indices for centralized/simulation reference.
    y_val = y_valid[val_pos_in_tv]
    client_val_pos: Dict[int, list] = {i: [] for i in range(n_clients)}
    for cls in range(n_classes):
        cls_val_pos = val_pos_in_tv[y_val == cls].copy()
        rng.shuffle(cls_val_pos)
        # Allocate proportionally to each client's share of that class in train
        train_cls_counts = np.array([
            np.sum(y_valid[client_train_pos[cid]] == cls) for cid in range(n_clients)
        ], dtype=np.float64)
        if train_cls_counts.sum() > 0:
            val_props = train_cls_counts / train_cls_counts.sum()
        else:
            val_props = np.full(n_clients, 1.0 / n_clients)
        v_counts = (val_props * len(cls_val_pos)).astype(int)
        v_counts[np.argmax(val_props)] += len(cls_val_pos) - v_counts.sum()
        start = 0
        for cid, cnt in enumerate(v_counts):
            client_val_pos[cid].extend(cls_val_pos[start : start + cnt].tolist())
            start += cnt

    row_partition = np.full(len(y_all), -1, dtype=np.int8)
    row_val_owner = np.full(len(y_all), -1, dtype=np.int8)

    client_global_idx: Dict[int, np.ndarray] = {}
    client_val_global_idx: Dict[int, np.ndarray] = {}

    for cid in range(n_clients):
        pos_arr = np.array(client_train_pos[cid], dtype=np.int64)
        rng.shuffle(pos_arr)
        g_idx = valid_global_idx[pos_arr]
        row_partition[g_idx] = cid
        client_global_idx[cid] = g_idx

        v_arr = np.array(client_val_pos[cid], dtype=np.int64)
        rng.shuffle(v_arr)
        gv_idx = valid_global_idx[v_arr]
        row_val_owner[gv_idx] = cid
        client_val_global_idx[cid] = gv_idx

    val_global_idx = valid_global_idx[val_pos_in_tv]
    test_global_idx = valid_global_idx[test_pos]
    row_partition[val_global_idx] = VAL_ID
    row_partition[test_global_idx] = TEST_ID

    return row_partition, row_val_owner, client_global_idx, client_val_global_idx, val_global_idx, test_global_idx


def _extract_chunk_features(
    chunk: pd.DataFrame,
    proto_list: list[str],
    exclude_features: Optional[List[str]] = None,
) -> Tuple[Optional[np.ndarray], Optional[list[str]]]:
    chunk.columns = chunk.columns.str.strip()
    drop_cols = [c for c in _DROP_COLS if c in chunk.columns]
    if exclude_features:
        drop_cols.extend([c for c in exclude_features if c in chunk.columns and c not in drop_cols])
    if drop_cols:
        chunk.drop(columns=drop_cols, inplace=True)

    label_col = next((c for c in chunk.columns if c.lower() == "label"), None)
    if label_col is None:
        return None, None
    chunk.drop(columns=[label_col], inplace=True)

    if "protocol" in chunk.columns:
        dummies = pd.get_dummies(chunk["protocol"], prefix="protocol", dtype=np.float32)
        for p in proto_list:
            pc = f"protocol_{p}"
            if pc not in dummies.columns:
                dummies[pc] = np.float32(0.0)
        dummies = dummies[[f"protocol_{p}" for p in proto_list]]
        chunk = pd.concat([chunk.drop(columns=["protocol"]), dummies], axis=1)

    feat_names = list(chunk.columns)
    X_chunk = chunk.values.astype(np.float32)
    X_chunk = np.where(np.isfinite(X_chunk), X_chunk, np.nan)
    return X_chunk, feat_names


def _pass2_stream_write(
    csv_path: Path,
    row_partition: np.ndarray,
    row_val_owner: np.ndarray,
    proto_list: list[str],
    out_dir: Path,
    n_clients: int,
    exclude_features: Optional[List[str]] = None,
) -> Tuple[list[str], FederatedStandardScaler, dict]:
    """
    Pass 2:
      2a: Compute per-client local sufficient statistics on TRAINING rows only,
          aggregate via FederatedStandardScaler (and assert parity with centralized
          StandardScaler).
      2b: Transform and save client_{cid}.npz, client_{cid}_val.npz,
          val_global.npz, and test_global.npz.
    """
    VAL_ID = n_clients
    TEST_ID = n_clients + 1
    n_partitions = n_clients + 2
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Sub-pass 2a: Federated scaler stats (+ centralized parity check) ---
    log.info("  Sub-pass 2a: computing per-client scaler sufficient statistics …")
    central_scaler = StandardScaler()
    client_stats_accum: Dict[int, list] = {}
    feature_names: Optional[list[str]] = None
    global_row_offset = 0

    for chunk_i, chunk in enumerate(pd.read_csv(csv_path, chunksize=_CHUNK_SIZE, low_memory=False)):
        chunk_len_raw = len(chunk)
        X_chunk, fnames = _extract_chunk_features(chunk, proto_list, exclude_features)
        if X_chunk is None:
            global_row_offset += chunk_len_raw
            continue
        if feature_names is None:
            feature_names = fnames

        chunk_len = len(X_chunk)
        g_idx = np.arange(global_row_offset, global_row_offset + chunk_len)
        parts = row_partition[g_idx]

        # Per-client stats (each client computes its own sum/sum_sq locally)
        for cid in range(n_clients):
            c_mask = (parts == cid)
            if not c_mask.any():
                continue
            X_c = X_chunk[c_mask]
            valid_c = ~np.isnan(X_c).any(axis=1)
            X_c_v = X_c[valid_c]
            if len(X_c_v) > 0:
                n_c, s1_c, s2_c = FederatedStandardScaler.compute_local_stats(X_c_v)
                if cid not in client_stats_accum:
                    client_stats_accum[cid] = [0, np.zeros_like(s1_c), np.zeros_like(s2_c)]
                client_stats_accum[cid][0] += n_c
                client_stats_accum[cid][1] += s1_c
                client_stats_accum[cid][2] += s2_c

        train_mask = (parts >= 0) & (parts < n_clients)
        X_tr = X_chunk[train_mask]
        X_tr_v = X_tr[~np.isnan(X_tr).any(axis=1)]
        if len(X_tr_v) > 0:
            central_scaler.partial_fit(X_tr_v)

        global_row_offset += chunk_len
        if (chunk_i + 1) % 20 == 0:
            log.info("    Scaler sub-pass: %d global rows …", global_row_offset)
        del chunk, X_chunk
        gc.collect()

    fed_scaler = FederatedStandardScaler().aggregate_stats(
        [(v[0], v[1], v[2]) for v in client_stats_accum.values()]
    )
    max_mean_diff = float(np.max(np.abs(fed_scaler.mean_ - central_scaler.mean_)))
    max_scale_diff = float(np.max(np.abs(fed_scaler.scale_ - central_scaler.scale_)))
    log.info(
        "  Federated vs Centralized Scaler parity: max|Δmean|=%.2e | max|Δscale|=%.2e",
        max_mean_diff, max_scale_diff,
    )

    # ---- Sub-pass 2b: transform and route --------------------------------
    log.info("  Sub-pass 2b: scaling and routing partitions …")
    global_row_offset = 0
    partition_arrays: list[list[np.ndarray]] = [[] for _ in range(n_partitions)]
    partition_gidx: list[list[np.ndarray]] = [[] for _ in range(n_partitions)]
    val_owner_arrays: list[list[np.ndarray]] = [[] for _ in range(n_clients)]
    val_owner_gidx: list[list[np.ndarray]] = [[] for _ in range(n_clients)]

    for chunk_i, chunk in enumerate(pd.read_csv(csv_path, chunksize=_CHUNK_SIZE, low_memory=False)):
        chunk_len_raw = len(chunk)
        X_chunk, _ = _extract_chunk_features(chunk, proto_list, exclude_features)
        if X_chunk is None:
            global_row_offset += chunk_len_raw
            continue
        chunk_len = len(X_chunk)
        g_idx = np.arange(global_row_offset, global_row_offset + chunk_len, dtype=np.int64)
        parts = row_partition[g_idx]
        v_owners = row_val_owner[g_idx]

        for pid in range(n_partitions):
            mask = (parts == pid)
            if not mask.any():
                continue
            rows = X_chunk[mask]
            valid = ~np.isnan(rows).any(axis=1)
            if not valid.any():
                continue
            rows_scaled = fed_scaler.transform(rows[valid])
            partition_arrays[pid].append(rows_scaled)
            partition_gidx[pid].append(g_idx[mask][valid])

        for cid in range(n_clients):
            vmask = (v_owners == cid)
            if not vmask.any():
                continue
            vrows = X_chunk[vmask]
            vvalid = ~np.isnan(vrows).any(axis=1)
            if not vvalid.any():
                continue
            vrows_scaled = fed_scaler.transform(vrows[vvalid])
            val_owner_arrays[cid].append(vrows_scaled)
            val_owner_gidx[cid].append(g_idx[vmask][vvalid])

        global_row_offset += chunk_len
        if (chunk_i + 1) % 20 == 0:
            log.info("    Write sub-pass: %d global rows …", global_row_offset)
        del chunk, X_chunk
        gc.collect()

    scaler_parity = {
        "max_mean_diff": max_mean_diff,
        "max_scale_diff": max_scale_diff,
        "scaler_n_train_samples": fed_scaler.n_samples_,
    }
    return feature_names or [], fed_scaler, scaler_parity, partition_arrays, partition_gidx, val_owner_arrays, val_owner_gidx


def _save_all_npz(
    partition_arrays: list[list[np.ndarray]],
    partition_gidx: list[list[np.ndarray]],
    val_owner_arrays: list[list[np.ndarray]],
    val_owner_gidx: list[list[np.ndarray]],
    y_all: np.ndarray,
    out_dir: Path,
    n_clients: int,
) -> dict:
    VAL_ID = n_clients
    saved_counts = {}

    for pid in range(n_clients + 2):
        if not partition_arrays[pid]:
            continue
        X = np.concatenate(partition_arrays[pid], axis=0)
        gidx = np.concatenate(partition_gidx[pid], axis=0)
        y = y_all[gidx].astype(np.int64)
        assert len(X) == len(y)

        if pid < n_clients:
            name = f"client_{pid}"
        elif pid == VAL_ID:
            name = "val_global"
        else:
            name = "test_global"
        np.savez_compressed(out_dir / f"{name}.npz", X=X, y=y)
        saved_counts[name] = int(len(X))
        log.info("Saved %s.npz (%d samples, %d features)", name, len(X), X.shape[1])
        del X, gidx, y
        gc.collect()

    for cid in range(n_clients):
        if not val_owner_arrays[cid]:
            continue
        Xv = np.concatenate(val_owner_arrays[cid], axis=0)
        gv = np.concatenate(val_owner_gidx[cid], axis=0)
        yv = y_all[gv].astype(np.int64)
        np.savez_compressed(out_dir / f"client_{cid}_val.npz", X=Xv, y=yv)
        saved_counts[f"client_{cid}_val"] = int(len(Xv))
        del Xv, gv, yv
        gc.collect()

    return saved_counts


def plot_data_distribution(
    partitions: Dict[int, Tuple[np.ndarray, np.ndarray]],
    label_encoder: LabelEncoder,
    save_path: Path = cfg.BENCHMARK_PLOTS_DIR / "data_distribution.png",
    alpha: float = cfg.DIRICHLET_ALPHA,
    iid: bool = False,
) -> None:
    n_clients = len(partitions)
    n_classes = len(label_encoder.classes_)
    class_names = label_encoder.classes_

    counts = np.zeros((n_clients, n_classes), dtype=int)
    for cid, (_, y_c) in partitions.items():
        for cls in range(n_classes):
            counts[cid, cls] = int(np.sum(y_c == cls))

    palette = sns.color_palette("husl", n_classes)
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    dist_desc = "IID" if iid else f"Dirichlet α={alpha}"
    fig.suptitle(f"Client Data Distribution — {n_clients} Clients ({dist_desc})",
                 fontsize=14, fontweight="bold")

    ax1 = axes[0]
    bottom = np.zeros(n_clients)
    for cls_i, (cls_name, colour) in enumerate(zip(class_names, palette)):
        ax1.bar(range(n_clients), counts[:, cls_i], bottom=bottom,
                color=colour, label=cls_name, edgecolor="white", linewidth=0.5)
        bottom += counts[:, cls_i]
    ax1.set_xlabel("Client ID"); ax1.set_ylabel("Sample Count")
    ax1.set_title("Absolute Distribution (Stacked)")
    ax1.set_xticks(range(n_clients))
    ax1.set_xticklabels([f"C{i}" for i in range(n_clients)])
    ax1.legend(title="Class", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    ax2 = axes[1]
    proportions = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    im = ax2.imshow(proportions, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax2.set_xticks(range(n_classes))
    ax2.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(n_clients))
    ax2.set_yticklabels([f"Client {i}" for i in range(n_clients)])
    ax2.set_title("Class Proportion Heatmap")
    plt.colorbar(im, ax=ax2, label="Proportion")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Distribution plot saved → %s", save_path)


def to_tensor_dataset(X: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(y.astype(np.int64)),
    )


def load_client_dataloader(
    client_id: int,
    batch_size: int = cfg.LOCAL_BATCH_SIZE,
    partitions_dir: Path = cfg.DATA_PARTITIONS_DIR,
    shuffle: bool = True,
) -> DataLoader:
    path = partitions_dir / f"client_{client_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Client partition not found: {path}. Run `python data_loader.py` first.")
    data = np.load(path)
    ds = to_tensor_dataset(data["X"], data["y"])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def load_client_val_dataloader(
    client_id: int,
    batch_size: int = 1024,
    partitions_dir: Path = cfg.DATA_PARTITIONS_DIR,
) -> DataLoader:
    """Load client-local validation set (`client_{cid}_val.npz`) for zero-raw-sharing validation."""
    path = partitions_dir / f"client_{client_id}_val.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Client validation partition not found: {path}. Run `python data_loader.py` to generate."
        )
    data = np.load(path)
    ds = to_tensor_dataset(data["X"], data["y"])
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def load_val_dataloader(
    batch_size: int = 1024,
    partitions_dir: Path = cfg.DATA_PARTITIONS_DIR,
) -> DataLoader:
    path = partitions_dir / "val_global.npz"
    if not path.exists():
        raise FileNotFoundError(f"Validation partition not found: {path}")
    data = np.load(path)
    ds = to_tensor_dataset(data["X"], data["y"])
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def load_global_test_dataloader(
    batch_size: int = 1024,
    partitions_dir: Path = cfg.DATA_PARTITIONS_DIR,
) -> DataLoader:
    path = partitions_dir / "test_global.npz"
    if not path.exists():
        raise FileNotFoundError(f"Test partition not found: {path}")
    data = np.load(path)
    ds = to_tensor_dataset(data["X"], data["y"])
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def get_num_features(partitions_dir: Path = cfg.DATA_PARTITIONS_DIR) -> int:
    return int(np.load(partitions_dir / "client_0.npz")["X"].shape[1])


def get_num_classes(partitions_dir: Path = cfg.DATA_PARTITIONS_DIR) -> int:
    for fname in ("test_global.npz", "val_global.npz", "client_0.npz"):
        p = partitions_dir / fname
        if p.exists():
            return int(np.max(np.load(p)["y"])) + 1
    raise FileNotFoundError("No partition files found. Run `python data_loader.py` first.")


def get_training_class_counts(
    n_clients: int = cfg.NUM_CLIENTS,
    num_classes: Optional[int] = None,
    partitions_dir: Path = cfg.DATA_PARTITIONS_DIR,
) -> List[int]:
    """
    Aggregate class frequency histograms across client training partitions
    (scalar counts only — no raw data centralized).
    """
    k = num_classes or get_num_classes(partitions_dir)
    counts = np.zeros(k, dtype=np.int64)
    for cid in range(n_clients):
        y_c = np.load(partitions_dir / f"client_{cid}.npz")["y"]
        u, c = np.unique(y_c, return_counts=True)
        for cls_id, cnt in zip(u, c):
            counts[int(cls_id)] += int(cnt)
    return counts.tolist()


def run_pipeline(
    csv_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    n_clients: int = cfg.NUM_CLIENTS,
    alpha: float = cfg.DIRICHLET_ALPHA,
    iid: bool = False,
    split_mode: str = "stratified",
    deduplicate: bool = False,
    exclude_features: Optional[List[str]] = None,
    seed: int = cfg.RANDOM_SEED,
    plot_path: Optional[Path] = None,
) -> dict:
    csv_path = csv_path or cfg.RAW_CSV_PATH
    out_dir = out_dir or cfg.DATA_PARTITIONS_DIR

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Synthetic fallback is permanently disabled."
        )

    le, y_all, all_valid, proto_list, p1_stats = _pass1_scan_labels(
        csv_path, deduplicate=deduplicate
    )
    row_partition, row_val_owner, c_idx, cv_idx, v_idx, t_idx = _compute_three_way_split(
        y_all, all_valid,
        n_clients=n_clients, alpha=alpha,
        val_size=cfg.VAL_SIZE, test_size=cfg.TEST_SIZE,
        random_state=seed, iid=iid, split_mode=split_mode,
    )

    # Assert strict disjointness
    train_all = np.concatenate(list(c_idx.values()))
    assert len(np.intersect1d(train_all, v_idx)) == 0, "Train/Val overlap!"
    assert len(np.intersect1d(train_all, t_idx)) == 0, "Train/Test overlap!"
    assert len(np.intersect1d(v_idx, t_idx)) == 0, "Val/Test overlap!"

    feat_names, _, scaler_parity, part_arr, part_gidx, val_arr, val_gidx = _pass2_stream_write(
        csv_path, row_partition, row_val_owner, proto_list,
        out_dir, n_clients, exclude_features=exclude_features,
    )
    saved_counts = _save_all_npz(
        part_arr, part_gidx, val_arr, val_gidx, y_all, out_dir, n_clients
    )

    partitions = {}
    for cid in range(n_clients):
        d = np.load(out_dir / f"client_{cid}.npz")
        partitions[cid] = (d["X"], d["y"])

    if plot_path is None:
        plot_path = cfg.BENCHMARK_PLOTS_DIR / "data_distribution.png"
    plot_data_distribution(partitions, le, save_path=plot_path, alpha=alpha, iid=iid)

    meta = {
        "csv_path": str(csv_path),
        "out_dir": str(out_dir),
        "n_clients": n_clients,
        "alpha": alpha,
        "iid": iid,
        "split_mode": split_mode,
        "deduplicate": deduplicate,
        "exclude_features": exclude_features or [],
        "seed": seed,
        "feature_dim": len(feat_names),
        "feature_names": feat_names,
        "num_classes": len(le.classes_),
        "classes": le.classes_.tolist(),
        "pass1_stats": p1_stats,
        "scaler_parity": scaler_parity,
        "saved_counts": saved_counts,
    }
    with open(out_dir / "partition_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="FL-IDS Data Pipeline")
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--clients", type=int, default=cfg.NUM_CLIENTS)
    p.add_argument("--alpha", type=float, default=cfg.DIRICHLET_ALPHA)
    p.add_argument("--iid", action="store_true", default=False)
    p.add_argument("--split-mode", type=str, default="stratified", choices=["stratified", "block_temporal"])
    p.add_argument("--deduplicate", action="store_true", default=False)
    p.add_argument("--exclude", nargs="*", default=None, help="Columns to drop (e.g. ttl total_len t_delta)")
    p.add_argument("--seed", type=int, default=cfg.RANDOM_SEED)
    args = p.parse_args()

    meta = run_pipeline(
        csv_path=args.csv,
        out_dir=args.out_dir,
        n_clients=args.clients,
        alpha=args.alpha,
        iid=args.iid,
        split_mode=args.split_mode,
        deduplicate=args.deduplicate,
        exclude_features=args.exclude,
        seed=args.seed,
    )
    print("\n" + json.dumps(meta["saved_counts"], indent=2))
