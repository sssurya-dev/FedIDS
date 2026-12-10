"""
tests/test_preprocessing.py — Phase B Unit Tests for Preprocessing,
Three-Way Split Disjointness, Federated Scaler Parity, and Leakage Controls.
"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config as cfg
from data_loader import (
    FederatedStandardScaler,
    _compute_three_way_split,
    map_family,
    run_pipeline,
)


class TestPreprocessing(unittest.TestCase):
    def test_missing_csv_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            run_pipeline(csv_path=Path("non_existent_dataset_12345.csv"))

    def test_label_consolidation(self):
        self.assertEqual(map_family("DoS Hulk"), "DoS")
        self.assertEqual(map_family("DoS slowloris"), "DoS")
        self.assertEqual(map_family("DDoS"), "DDoS")
        self.assertEqual(map_family("FTP-Patator"), "Brute Force")
        self.assertEqual(map_family("SSH-Patator"), "Brute Force")
        self.assertEqual(map_family("Web Attack – XSS"), "Web Attack")
        self.assertEqual(map_family("BENIGN"), "BENIGN")

    def test_three_way_split_disjointness_both_modes(self):
        rng = np.random.default_rng(42)
        y_all = rng.choice([0, 1, 2, 3], size=1000, p=[0.4, 0.3, 0.2, 0.1]).astype(np.int32)
        all_valid = np.ones(1000, dtype=bool)
        all_valid[50:60] = False  # simulate skipped rows

        for mode in ["stratified", "block_temporal"]:
            rp, rv, c_idx, cv_idx, v_idx, t_idx = _compute_three_way_split(
                y_all, all_valid, n_clients=5, alpha=0.5, split_mode=mode, random_state=42
            )
            train_all = np.concatenate(list(c_idx.values()))
            cval_all = np.concatenate(list(cv_idx.values()))
            self.assertEqual(len(np.intersect1d(train_all, v_idx)), 0)
            self.assertEqual(len(np.intersect1d(train_all, t_idx)), 0)
            self.assertEqual(len(np.intersect1d(v_idx, t_idx)), 0)
            # Client local val must equal global val
            self.assertEqual(set(cval_all.tolist()), set(v_idx.tolist()))

    def test_federated_scaler_matches_centralized(self):
        rng = np.random.default_rng(7)
        X1 = rng.normal(loc=2.0, scale=3.0, size=(300, 10)).astype(np.float32)
        X2 = rng.normal(loc=-1.0, scale=0.5, size=(500, 10)).astype(np.float32)
        X_all = np.vstack([X1, X2])

        c_scaler = StandardScaler().fit(X_all)
        s1 = FederatedStandardScaler.compute_local_stats(X1)
        s2 = FederatedStandardScaler.compute_local_stats(X2)
        f_scaler = FederatedStandardScaler().aggregate_stats([s1, s2])

        np.testing.assert_allclose(f_scaler.mean_, c_scaler.mean_, atol=1e-5)
        np.testing.assert_allclose(f_scaler.scale_, c_scaler.scale_, atol=1e-5)
        np.testing.assert_allclose(f_scaler.transform(X_all), c_scaler.transform(X_all), atol=1e-4)

    def test_end_to_end_mini_csv_dedup_and_exclude(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv_p = tmp_p / "mini.csv"
            out_p = tmp_p / "parts"
            # 120 rows with 20 duplicates
            rng = np.random.default_rng(42)
            rows = []
            for i in range(100):
                rows.append({
                    "payload_byte_1": float(rng.integers(0, 255)),
                    "payload_byte_2": float(rng.integers(0, 255)),
                    "ttl": 62 if i % 2 == 0 else 128,
                    "total_len": 100 + i,
                    "protocol": "tcp" if i % 3 else "udp",
                    "t_delta": 0.001 * i,
                    "label": "BENIGN" if i < 60 else ("DoS Hulk" if i < 85 else "DDoS"),
                })
            rows.extend(rows[:20])  # exact duplicates
            pd.DataFrame(rows).to_csv(csv_p, index=False)

            meta = run_pipeline(
                csv_path=csv_p,
                out_dir=out_p,
                n_clients=3,
                alpha=0.5,
                deduplicate=True,
                exclude_features=["ttl"],
                plot_path=tmp_p / "dist.png",
            )
            self.assertEqual(meta["pass1_stats"]["dropped_duplicate_rows"], 20)
            self.assertEqual(meta["feature_dim"], 6)  # 2 payload + total_len + t_delta + 2 proto (ttl dropped)
            self.assertTrue((out_p / "client_0_val.npz").exists())


if __name__ == "__main__":
    unittest.main()
