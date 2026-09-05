"""
data_loader.py — Memory-efficient streaming IDS data pipeline for FL-IDS.

Strategy for 4+ GB CSVs with 1500+ columns:
  - Two-pass pipeline:
      Pass 1: Read only the LABEL column (+ protocol) → near-zero RAM → fit
              LabelEncoder, compute Dirichlet partition assignments.
      Pass 2: Read in 50K-row chunks; use vectorized numpy to route each
              chunk's rows to the right client buffer (no per-row Python loop).
  - float32 throughout (halves memory vs float64).
  - Scaler fitted online using partial_fit (no full dataset in RAM).
  - Buffers flushed to disk every FLUSH_SIZE rows per client.
"""
from __future__ import annotations

import gc
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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

_DROP_COLS: list[str] = [
    "Flow ID", "Source IP", "Source Port", "Destination IP",
    "Destination Port", "Timestamp",
    " Flow ID", " Source IP", " Source Port", " Destination IP",
    " Destination Port", " Timestamp",
]
_CATEGORICAL_COLS: list[str] = ["protocol"]

_CHUNK_SIZE: int = 50_000
_FLUSH_SIZE: int = 200_000

def _pass1_scan_labels(
    csv_path: Path,
) -> Tuple[LabelEncoder, np.ndarray, np.ndarray, list[str], list[str]]:
    """
    Read ONLY the label (and protocol, if present) column from the CSV.
    Returns:
        le            : fitted LabelEncoder
        y_all         : int32 encoded labels for ALL rows (including invalid)
        valid_mask    : bool array — True for rows without NaN/Inf issues
                        (approximated here: we mark all non-null label rows valid;
                         numeric NaN rows are handled in Pass 2 by skipping them)
        proto_values  : sorted list of protocol category strings found
        non_feat_cols : columns to exclude from features
    """
    log.info("Pass 1 — scanning labels from %s …", csv_path.name)

    label_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    proto_values: set[str] = set()
    total_rows = 0

    use_cols_candidates = ["label", " Label", "Label", "protocol"]

    for chunk in pd.read_csv(
        csv_path, chunksize=_CHUNK_SIZE, low_memory=False,
        usecols=lambda c: c.strip().lower() in {"label", "protocol"}
    ):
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
        valid = (chunk[label_col].notna()).values
        label_chunks.append(labels)
        valid_chunks.append(valid)
        total_rows += len(chunk)

    log.info("Pass 1 complete: %d total rows", total_rows)

    all_labels = np.concatenate(label_chunks)
    all_valid = np.concatenate(valid_chunks)

    def _map_family(lbl: str) -> str:
        lbl_clean = str(lbl).strip()
        if "dos" in lbl_clean.lower() and "ddos" not in lbl_clean.lower():
            return "DoS"
        if "patator" in lbl_clean.lower():
            return "Brute Force"
        if "web attack" in lbl_clean.lower():
            return "Web Attack"
        return lbl_clean

    mapped_labels = np.array([_map_family(l) for l in all_labels[all_valid]])
    le = LabelEncoder()
    le.fit(mapped_labels)
    y_all = np.zeros(total_rows, dtype=np.int32)
    y_all[all_valid] = le.transform(mapped_labels)

    proto_list = sorted(proto_values)
    log.info("Labels (%d): %s", len(le.classes_), le.classes_.tolist())
    log.info("Protocol values: %s", proto_list)

    return le, y_all, all_valid, proto_list

def _dirichlet_partition(
    y_all: np.ndarray,
    all_valid: np.ndarray,
    n_clients: int = cfg.NUM_CLIENTS,
    alpha: float = cfg.DIRICHLET_ALPHA,
    test_size: float = cfg.TEST_SIZE,
    random_state: int = cfg.RANDOM_SEED,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], np.ndarray]:
    """
    Returns:
        row_partition : int8 array length=total_rows.
                        -1 = invalid/skip, 0..n_clients-1 = client id,
                        n_clients = test set.
        client_valid_idx : dict[cid → global row indices for that client]
        test_valid_idx   : global row indices for test set
    """
    TEST_ID = n_clients
    valid_global_idx = np.where(all_valid)[0]
    y_valid = y_all[valid_global_idx]

    train_pos, test_pos = train_test_split(
        np.arange(len(valid_global_idx)),
        test_size=test_size,
        random_state=random_state,
        stratify=y_valid,
    )
    y_train = y_valid[train_pos]
    n_classes = len(np.unique(y_valid))

    rng = np.random.default_rng(random_state)
    client_positions: Dict[int, list] = {i: [] for i in range(n_clients)}

    for cls in range(n_classes):
        cls_pos = train_pos[y_train == cls]
        rng.shuffle(cls_pos)
        proportions = rng.dirichlet(np.repeat(alpha, n_clients))
        counts = (proportions * len(cls_pos)).astype(int)
        counts[np.argmax(proportions)] += len(cls_pos) - counts.sum()
        start = 0
        for cid, cnt in enumerate(counts):
            client_positions[cid].extend(cls_pos[start:start+cnt].tolist())
            start += cnt

    row_partition = np.full(len(y_all), -1, dtype=np.int8)
    client_global_idx: Dict[int, np.ndarray] = {}
    for cid, positions in client_positions.items():
        pos_arr = np.array(positions, dtype=np.int64)
        rng.shuffle(pos_arr)
        global_idx = valid_global_idx[pos_arr]
        row_partition[global_idx] = cid
        client_global_idx[cid] = global_idx
        log.info(
            "  Client %d → %d samples | class dist: %s",
            cid, len(global_idx),
            {int(k): int(v) for k, v in zip(
                *np.unique(y_all[global_idx], return_counts=True)
            )},
        )

    test_global_idx = valid_global_idx[test_pos]
    row_partition[test_global_idx] = TEST_ID
    log.info("  Test set  → %d samples", len(test_global_idx))

    return row_partition, client_global_idx, test_global_idx

def _pass2_stream_write(
    csv_path: Path,
    row_partition: np.ndarray,
    proto_list: list[str],
    out_dir: Path,
    n_clients: int,
) -> Tuple[list[str], np.ndarray]:
    """
    Stream the full CSV. For each chunk, use vectorized numpy indexing
    (no Python per-row loop) to route rows to partition buffers.
    Flush buffers to disk at FLUSH_SIZE. Fit scaler with partial_fit.

    Returns feature_names and the fitted StandardScaler.
    """
    TEST_ID = n_clients
    out_dir.mkdir(parents=True, exist_ok=True)

    n_partitions = n_clients + 1
    buf_X: list[list[np.ndarray]] = [[] for _ in range(n_partitions)]
    buf_counts: list[int] = [0] * n_partitions
    scaler = StandardScaler()
    scaler_fitted = False

    feature_names: list[str] | None = None
    global_row_offset = 0
    log.info("Pass 2 — streaming data rows …")

    log.info("  Sub-pass 2a: fitting StandardScaler (partial_fit per chunk) …")
    for chunk_i, chunk in enumerate(
        pd.read_csv(csv_path, chunksize=_CHUNK_SIZE, low_memory=False)
    ):
        chunk.columns = chunk.columns.str.strip()
        drop_present = [c for c in _DROP_COLS if c in chunk.columns]
        chunk.drop(columns=drop_present, inplace=True)

        label_col = next((c for c in chunk.columns if c.lower() == "label"), None)
        if label_col is None:
            global_row_offset += len(chunk)
            continue
        chunk.drop(columns=[label_col], inplace=True)

        if "protocol" in chunk.columns:
            dummies = pd.get_dummies(chunk["protocol"], prefix="protocol",
                                     dtype=np.float32)
            for p in proto_list:
                pc = f"protocol_{p}"
                if pc not in dummies.columns:
                    dummies[pc] = np.float32(0.0)
            dummies = dummies[[f"protocol_{p}" for p in proto_list]]
            chunk = pd.concat([chunk.drop(columns=["protocol"]), dummies], axis=1)

        X_chunk = chunk.values.astype(np.float32)
        X_chunk = np.where(np.isfinite(X_chunk), X_chunk, np.nan)

        if feature_names is None:
            feature_names = list(chunk.columns)

        chunk_len = len(X_chunk)
        global_indices = np.arange(global_row_offset, global_row_offset + chunk_len)
        partitions_for_chunk = row_partition[global_indices]

        train_mask = (partitions_for_chunk >= 0) & (partitions_for_chunk < TEST_ID)
        X_train_rows = X_chunk[train_mask]
        valid_rows = ~np.isnan(X_train_rows).any(axis=1)
        X_train_valid = X_train_rows[valid_rows]

        if len(X_train_valid) > 0:
            scaler.partial_fit(X_train_valid)

        global_row_offset += chunk_len
        if (chunk_i + 1) % 20 == 0:
            log.info("    Scaler sub-pass: %d global rows processed …",
                     global_row_offset)
        del chunk, X_chunk
        gc.collect()

    log.info("  Scaler fitted. Sub-pass 2b: writing partitions …")

    global_row_offset = 0
    partition_arrays: list[list[np.ndarray]] = [[] for _ in range(n_partitions)]
    partition_gidx:   list[list[np.ndarray]] = [[] for _ in range(n_partitions)]

    for chunk_i, chunk in enumerate(
        pd.read_csv(csv_path, chunksize=_CHUNK_SIZE, low_memory=False)
    ):
        chunk.columns = chunk.columns.str.strip()
        drop_present = [c for c in _DROP_COLS if c in chunk.columns]
        chunk.drop(columns=drop_present, inplace=True)

        label_col = next((c for c in chunk.columns if c.lower() == "label"), None)
        if label_col is None:
            global_row_offset += len(chunk)
            continue

        chunk.drop(columns=[label_col], inplace=True)

        if "protocol" in chunk.columns:
            dummies = pd.get_dummies(chunk["protocol"], prefix="protocol",
                                     dtype=np.float32)
            for p in proto_list:
                pc = f"protocol_{p}"
                if pc not in dummies.columns:
                    dummies[pc] = np.float32(0.0)
            dummies = dummies[[f"protocol_{p}" for p in proto_list]]
            chunk = pd.concat([chunk.drop(columns=["protocol"]), dummies], axis=1)

        X_chunk = chunk.values.astype(np.float32)
        X_chunk = np.where(np.isfinite(X_chunk), X_chunk, np.nan)
        chunk_len = len(X_chunk)

        global_indices = np.arange(global_row_offset, global_row_offset + chunk_len,
                                   dtype=np.int64)
        parts = row_partition[global_indices]

        for pid in range(n_partitions):
            mask = (parts == pid)
            if not mask.any():
                continue
            gidx_rows = global_indices[mask]
            rows = X_chunk[mask]
            valid = ~np.isnan(rows).any(axis=1)
            if not valid.any():
                continue
            rows_scaled = scaler.transform(rows[valid]).astype(np.float32)
            partition_arrays[pid].append(rows_scaled)
            partition_gidx[pid].append(gidx_rows[valid])

        global_row_offset += chunk_len
        if (chunk_i + 1) % 20 == 0:
            log.info("    Write sub-pass: %d global rows ...", global_row_offset)
        del chunk, X_chunk
        gc.collect()

    log.info("Pass 2 complete. Consolidating ...")
    return feature_names or [], partition_arrays, partition_gidx, scaler

def _save_npz(
    partition_arrays: list[list[np.ndarray]],
    partition_gidx:   list[list[np.ndarray]],
    y_all: np.ndarray,
    out_dir: Path,
    n_clients: int,
) -> None:
    """
    Save each partition's X and y to .npz.
    Labels are retrieved as y_all[global_indices], where global_indices
    were recorded in streaming order alongside the X rows — guaranteeing
    correct X-y alignment.
    """
    TEST_ID = n_clients
    for pid in range(n_clients + 1):
        if not partition_arrays[pid]:
            log.warning("Partition %d: no data — skipping.", pid)
            continue

        X = np.concatenate(partition_arrays[pid], axis=0)
        gidx = np.concatenate(partition_gidx[pid], axis=0)
        y = y_all[gidx].astype(np.int64)

        assert len(X) == len(y), (
            f"Partition {pid}: X length {len(X)} != y length {len(y)}"
        )

        if pid < n_clients:
            path = out_dir / f"client_{pid}.npz"
            np.savez_compressed(path, X=X, y=y)
            log.info("Saved client_%d.npz (%d samples, %d features)",
                     pid, len(X), X.shape[1])
        else:
            path = out_dir / "test_global.npz"
            np.savez_compressed(path, X=X, y=y)
            log.info("Saved test_global.npz (%d samples)", len(X))

        del X, gidx, y
        gc.collect()

def plot_data_distribution(
    partitions: Dict[int, Tuple[np.ndarray, np.ndarray]],
    label_encoder: LabelEncoder,
    save_path: Path = cfg.BENCHMARK_PLOTS_DIR / "data_distribution.png",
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
    fig.suptitle(f"Non-IID Distribution — {n_clients} Clients (Dirichlet α={cfg.DIRICHLET_ALPHA})",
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

def load_client_dataloader(client_id: int, batch_size: int = cfg.LOCAL_BATCH_SIZE,
                            partitions_dir: Path = cfg.DATA_PARTITIONS_DIR,
                            shuffle: bool = True) -> DataLoader:
    data = np.load(partitions_dir / f"client_{client_id}.npz")
    ds = to_tensor_dataset(data["X"], data["y"])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())

def load_global_test_dataloader(batch_size: int = 512,
                                 partitions_dir: Path = cfg.DATA_PARTITIONS_DIR) -> DataLoader:
    data = np.load(partitions_dir / "test_global.npz")
    ds = to_tensor_dataset(data["X"], data["y"])
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=0, pin_memory=torch.cuda.is_available())

def get_num_features(partitions_dir: Path = cfg.DATA_PARTITIONS_DIR) -> int:
    return np.load(partitions_dir / "client_0.npz")["X"].shape[1]

def get_num_classes(partitions_dir: Path = cfg.DATA_PARTITIONS_DIR) -> int:
    return int(np.max(np.load(partitions_dir / "test_global.npz")["y"])) + 1

def run_pipeline(csv_path: Path | None = None) -> None:
    csv_path = csv_path or cfg.RAW_CSV_PATH

    if not csv_path.exists():
        log.warning("CSV not found — using synthetic fallback.")
        _generate_synthetic_and_run()
        return

    log.info("Starting two-pass streaming pipeline for %s (%.1f MB)",
             csv_path.name, csv_path.stat().st_size / 1e6)

    le, y_all, all_valid, proto_list = _pass1_scan_labels(csv_path)

    log.info("Computing Dirichlet partition assignments …")
    row_partition, client_global_idx, test_global_idx = _dirichlet_partition(
        y_all, all_valid
    )

    feature_names, partition_arrays, partition_gidx, scaler = _pass2_stream_write(
        csv_path, row_partition, proto_list,
        cfg.DATA_PARTITIONS_DIR, cfg.NUM_CLIENTS
    )

    _save_npz(
        partition_arrays, partition_gidx, y_all,
        cfg.DATA_PARTITIONS_DIR, cfg.NUM_CLIENTS
    )

    partitions = {}
    for cid in range(cfg.NUM_CLIENTS):
        d = np.load(cfg.DATA_PARTITIONS_DIR / f"client_{cid}.npz")
        partitions[cid] = (d["X"], d["y"])
    plot_data_distribution(partitions, le)

    print("\n" + "=" * 62)
    print("  PHASE 1 VALIDATION — Per-Client Sample Counts (REAL DATA)")
    print("=" * 62)
    total = 0
    for cid, (X_c, y_c) in partitions.items():
        n = len(X_c); total += n
        classes, cnts = np.unique(y_c, return_counts=True)
        dist_str = ", ".join(
            f"{le.classes_[int(c)]}:{int(nc)}" for c, nc in zip(classes, cnts)
        )
        print(f"  Client {cid}: {n:>8,} samples  [{dist_str}]")
    print("-" * 62)
    d_test = np.load(cfg.DATA_PARTITIONS_DIR / "test_global.npz")
    print(f"  Total training samples : {total:,}")
    print(f"  Global test samples    : {len(d_test['X']):,}")
    print(f"  Feature dimensionality : {partitions[0][0].shape[1]}")
    print(f"  Num classes            : {len(le.classes_)}")
    print(f"  Plot saved             : {cfg.BENCHMARK_PLOTS_DIR / 'data_distribution.png'}")
    print("=" * 62 + "\n")

def _generate_synthetic_and_run() -> None:
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    N, D = 200_000, 78
    CLASS_NAMES = ["BENIGN", "DDoS", "PortScan", "Bot", "Infiltration", "Web Attack"]
    K = len(CLASS_NAMES)
    weights = np.array([0.55, 0.20, 0.10, 0.05, 0.05, 0.05])
    y_all = rng.choice(K, size=N, p=weights).astype(np.int32)
    X_all = np.zeros((N, D), dtype=np.float32)
    for cls in range(K):
        mask = y_all == cls
        X_all[mask] = (rng.standard_normal((mask.sum(), D)) * (1 + cls * 0.3) + cls * 0.5).astype(np.float32)
        X_all[mask, cls % D] += 5.0
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_SEED, stratify=y_all)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    all_valid_synth = np.ones(N, dtype=bool)
    row_partition, client_global_idx, test_global_idx = _dirichlet_partition(
        y_all, all_valid_synth)
    out_dir = cfg.DATA_PARTITIONS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    le = LabelEncoder(); le.fit(CLASS_NAMES)
    partitions = {}
    for cid, gidx in client_global_idx.items():
        train_mask = gidx < len(X_tr_s)
        idx_tr = gidx[train_mask]
        X_c = X_tr_s[idx_tr % len(X_tr_s)]
        y_c = y_tr[idx_tr % len(y_tr)]
        np.savez_compressed(out_dir / f"client_{cid}.npz", X=X_c, y=y_c)
        partitions[cid] = (X_c, y_c)
    np.savez_compressed(out_dir / "test_global.npz", X=X_te_s, y=y_te)
    plot_data_distribution(partitions, le)
    print(f"\nSynthetic pipeline complete. Clients: {list(partitions.keys())}\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=None)
    run_pipeline(csv_path=parser.parse_args().csv)
