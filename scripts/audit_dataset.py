"""
scripts/audit_dataset.py — Phase B: Memory-Efficient Dataset Integrity,
Duplicate, Missing/Inf, Class Imbalance, and Feature-Leakage Audit.

Streams `data/raw/network_traffic.csv` in chunks so 4.91 GB fits comfortably
within RAM while producing exact reproducible statistics saved to
`benchmark/results/dataset_audit.json`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config as cfg

CHUNK_SIZE = 50_000


def map_family(lbl: str) -> str:
    lbl_clean = str(lbl).strip()
    lbl_lower = lbl_clean.lower()
    if "dos" in lbl_lower and "ddos" not in lbl_lower:
        return "DoS"
    if "patator" in lbl_lower:
        return "Brute Force"
    if "web attack" in lbl_lower:
        return "Web Attack"
    return lbl_clean


def audit_csv(csv_path: Path, compute_sha256: bool = True) -> dict:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    t0 = time.perf_counter()
    file_size = csv_path.stat().st_size

    sha256_hex = None
    if compute_sha256:
        h = hashlib.sha256()
        with open(csv_path, "rb") as f:
            while True:
                buf = f.read(8 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        sha256_hex = h.hexdigest()

    # Inspect schema
    head_df = pd.read_csv(csv_path, nrows=5, low_memory=False)
    raw_columns = list(head_df.columns)
    stripped_columns = [c.strip() for c in raw_columns]
    payload_cols = [c for c in stripped_columns if c.startswith("payload_byte_")]
    meta_cols = [c for c in stripped_columns if not c.startswith("payload_byte_")]

    raw_label_counts: Counter = Counter()
    mapped_label_counts: Counter = Counter()
    proto_counts: Counter = Counter()

    total_rows = 0
    missing_label_rows = 0
    rows_with_nan = 0
    rows_with_inf = 0
    total_nan_cells = 0
    total_inf_cells = 0

    # Streaming exact duplicate detection via 64-bit feature+label row hashes
    seen_all_hashes = set()
    seen_feat_hashes = set()
    exact_full_duplicates = 0
    exact_feature_duplicates = 0

    # Leakage diagnostics: per-mapped-class TTL / total_len / t_delta stats
    ttl_by_class: dict[str, Counter] = defaultdict(Counter)
    len_stats_by_class: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # count, sum, sum_sq
    tdelta_stats_by_class: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    # Track columns that are always zero across entire dataset
    nonzero_counts = None

    for chunk_idx, chunk in enumerate(
        pd.read_csv(csv_path, chunksize=CHUNK_SIZE, low_memory=False)
    ):
        chunk.columns = chunk.columns.str.strip()
        n_c = len(chunk)
        total_rows += n_c

        # Full row hashes (before label drop)
        row_hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
        for hv in row_hashes:
            hv_int = int(hv)
            if hv_int in seen_all_hashes:
                exact_full_duplicates += 1
            else:
                seen_all_hashes.add(hv_int)

        label_col = next((c for c in chunk.columns if c.lower() == "label"), None)
        if label_col is None:
            missing_label_rows += n_c
            continue

        raw_lbls = chunk[label_col]
        missing_mask = raw_lbls.isna()
        missing_label_rows += int(missing_mask.sum())

        valid_lbls = raw_lbls.dropna().astype(str).tolist()
        raw_label_counts.update(valid_lbls)
        mapped_lbls = [map_family(x) for x in valid_lbls]
        mapped_label_counts.update(mapped_lbls)

        if "protocol" in chunk.columns:
            proto_counts.update(chunk["protocol"].fillna("MISSING").astype(str).tolist())

        # Header-field stats per class (potential leakage audit)
        valid_df = chunk.loc[~missing_mask].copy()
        valid_df["_mapped_lbl"] = mapped_lbls
        if "ttl" in valid_df.columns:
            for lbl_val, grp in valid_df.groupby("_mapped_lbl")["ttl"]:
                ttl_by_class[lbl_val].update(grp.dropna().astype(int).tolist())
        if "total_len" in valid_df.columns:
            for lbl_val, grp in valid_df.groupby("_mapped_lbl")["total_len"]:
                vals = grp.dropna().to_numpy(dtype=np.float64)
                if len(vals) > 0:
                    s = len_stats_by_class[lbl_val]
                    s[0] += len(vals)
                    s[1] += float(vals.sum())
                    s[2] += float(np.square(vals).sum())
        if "t_delta" in valid_df.columns:
            for lbl_val, grp in valid_df.groupby("_mapped_lbl")["t_delta"]:
                vals = grp.dropna().to_numpy(dtype=np.float64)
                if len(vals) > 0:
                    s = tdelta_stats_by_class[lbl_val]
                    s[0] += len(vals)
                    s[1] += float(vals.sum())
                    s[2] += float(np.square(vals).sum())

        # Feature-only duplicate & NaN/Inf audit
        feat_df = chunk.drop(columns=[label_col])
        feat_hashes = pd.util.hash_pandas_object(feat_df, index=False).to_numpy()
        for hv in feat_hashes:
            hv_int = int(hv)
            if hv_int in seen_feat_hashes:
                exact_feature_duplicates += 1
            else:
                seen_feat_hashes.add(hv_int)

        if "protocol" in feat_df.columns:
            num_df = feat_df.drop(columns=["protocol"])
        else:
            num_df = feat_df

        arr = num_df.to_numpy(dtype=np.float32)
        nan_mask = np.isnan(arr)
        inf_mask = np.isinf(arr)
        total_nan_cells += int(nan_mask.sum())
        total_inf_cells += int(inf_mask.sum())
        rows_with_nan += int(nan_mask.any(axis=1).sum())
        rows_with_inf += int(inf_mask.any(axis=1).sum())

        nz = (np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0) != 0).sum(axis=0)
        if nonzero_counts is None:
            nonzero_counts = nz.astype(np.int64)
        else:
            nonzero_counts += nz.astype(np.int64)

        if (chunk_idx + 1) % 10 == 0:
            print(f"  Audited {total_rows:,} rows ...", flush=True)

    # Summarize class distribution
    total_valid = sum(mapped_label_counts.values())
    class_summary = {}
    for cls_name, cnt in sorted(mapped_label_counts.items()):
        class_summary[cls_name] = {
            "count": int(cnt),
            "pct": round(100.0 * cnt / max(total_valid, 1), 4),
        }

    counts_list = [v["count"] for v in class_summary.values()]
    imbalance_ratio = round(max(counts_list) / max(min(counts_list), 1), 2) if counts_list else 0.0

    # Summarize TTL top-3 values per class to check leakage
    ttl_summary = {}
    for cls_name, cntr in sorted(ttl_by_class.items()):
        tot_c = sum(cntr.values())
        top3 = [
            {"ttl": int(k), "count": int(v), "pct": round(100.0 * v / max(tot_c, 1), 2)}
            for k, v in cntr.most_common(3)
        ]
        ttl_summary[cls_name] = {
            "unique_ttls": len(cntr),
            "top3": top3,
        }

    def _summarize_moments(stats_dict):
        out = {}
        for k, (n, s1, s2) in sorted(stats_dict.items()):
            mean = s1 / max(n, 1.0)
            var = max(0.0, (s2 / max(n, 1.0)) - mean ** 2)
            out[k] = {"mean": round(mean, 4), "std": round(float(np.sqrt(var)), 4)}
        return out

    all_zero_cols = int((nonzero_counts == 0).sum()) if nonzero_counts is not None else 0

    # Check auxiliary file in data/raw if present
    aux_files = {}
    for p in sorted(cfg.DATA_RAW_DIR.glob("*.csv")):
        if p.name != csv_path.name:
            aux_head = pd.read_csv(p, nrows=3, low_memory=False)
            aux_files[p.name] = {
                "size_bytes": p.stat().st_size,
                "num_columns": len(aux_head.columns),
                "sample_columns": list(aux_head.columns[:10]),
            }

    elapsed = time.perf_counter() - t0
    report = {
        "file_path": str(csv_path),
        "file_size_bytes": file_size,
        "sha256": sha256_hex,
        "audit_duration_s": round(elapsed, 2),
        "schema": {
            "total_csv_columns": len(raw_columns),
            "payload_byte_columns": len(payload_cols),
            "non_payload_columns": meta_cols,
            "encoded_feature_dim": len(payload_cols) + (len(meta_cols) - 2) + len(proto_counts),
        },
        "row_integrity": {
            "total_rows": total_rows,
            "missing_label_rows": missing_label_rows,
            "rows_with_nan": rows_with_nan,
            "rows_with_inf": rows_with_inf,
            "total_nan_cells": total_nan_cells,
            "total_inf_cells": total_inf_cells,
            "exact_full_duplicates": exact_full_duplicates,
            "exact_full_duplicate_pct": round(100.0 * exact_full_duplicates / max(total_rows, 1), 4),
            "exact_feature_duplicates": exact_feature_duplicates,
            "exact_feature_duplicate_pct": round(100.0 * exact_feature_duplicates / max(total_rows, 1), 4),
            "all_zero_numeric_columns": all_zero_cols,
        },
        "protocol_distribution": dict(proto_counts),
        "raw_label_distribution": dict(sorted(raw_label_counts.items())),
        "consolidated_class_distribution": class_summary,
        "imbalance_ratio_max_min": imbalance_ratio,
        "leakage_diagnostics": {
            "ttl_by_class": ttl_summary,
            "total_len_by_class": _summarize_moments(len_stats_by_class),
            "t_delta_by_class": _summarize_moments(tdelta_stats_by_class),
        },
        "auxiliary_raw_files": aux_files,
    }
    return report


if __name__ == "__main__":
    rep = audit_csv(cfg.RAW_CSV_PATH, compute_sha256=True)
    out_path = cfg.BENCHMARK_RESULTS_DIR / "dataset_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\nDataset audit saved -> {out_path}")
    print(json.dumps({
        "total_rows": rep["row_integrity"]["total_rows"],
        "exact_full_duplicates": rep["row_integrity"]["exact_full_duplicates"],
        "rows_with_nan": rep["row_integrity"]["rows_with_nan"],
        "rows_with_inf": rep["row_integrity"]["rows_with_inf"],
        "imbalance_ratio": rep["imbalance_ratio_max_min"],
        "classes": rep["consolidated_class_distribution"],
    }, indent=2))
