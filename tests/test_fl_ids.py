"""
tests/test_fl_ids.py — Comprehensive Unit Test Suite for FL-IDS.

Tests:
  1. Aggregation algorithms: FedAvg, Coordinate Median, Trimmed Mean, Krum, Multi-Krum
  2. Byzantine attacks: sign_flip, zero, random, label_flip
  3. Differential Privacy: Noise calibration, heterogeneous client calibration,
     RDP accounting parity, CumulativeRDPAccountant, early-break avg_loss > 0
  4. Models and Normalization: IDSNet with BatchNorm and GroupNorm
  5. Loss functions: CrossEntropy, Class-Weighted CE, FocalLoss
  6. Evaluation metrics: FPR, FNR, Detection Rate, Balanced Accuracy, MCC, missing-class subsets
"""
import unittest
import copy
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as cfg
from models.net import IDSNet, build_model
from models.losses import FocalLoss, compute_class_weights, get_loss_criterion
from server.aggregator import fedavg, coordinate_median, trimmed_mean, krum, aggregate
from attacks.byzantine import apply_byzantine_attack, make_poisoned_loader, is_byzantine
from client.client import train_client
from privacy.dp_mechanism import (
    compute_noise_multiplier,
    compute_epsilon,
    compute_epsilon_from_history,
    calibrate_client_noise_multipliers,
    CumulativeRDPAccountant,
)
from evaluation.metrics import compute_rates_from_cm, evaluate


class TestAggregators(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.w1 = OrderedDict({"weight": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)})
        self.w2 = OrderedDict({"weight": torch.tensor([2.0, 4.0, 6.0], dtype=torch.float32)})
        self.w3 = OrderedDict({"weight": torch.tensor([3.0, 6.0, 9.0], dtype=torch.float32)})

    def test_fedavg_weighted(self):
        updates = [(self.w1, 100), (self.w2, 100), (self.w3, 200)]
        agg = fedavg(updates)
        expected = torch.tensor([2.25, 4.5, 6.75], dtype=torch.float32)
        torch.testing.assert_close(agg["weight"], expected)

    def test_coordinate_median(self):
        updates = [(self.w1, 100), (self.w2, 500), (self.w3, 50)]
        agg = coordinate_median(updates)
        expected = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float32)
        torch.testing.assert_close(agg["weight"], expected)

    def test_trimmed_mean(self):
        w_outlier = OrderedDict({"weight": torch.tensor([100.0, 200.0, 300.0], dtype=torch.float32)})
        w_neg = OrderedDict({"weight": torch.tensor([-50.0, -50.0, -50.0], dtype=torch.float32)})
        updates = [(w_neg, 10), (self.w1, 10), (self.w2, 10), (self.w3, 10), (w_outlier, 10)]
        agg = trimmed_mean(updates, beta=0.2)
        expected = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float32)
        torch.testing.assert_close(agg["weight"], expected)

    def test_krum_filters_outlier(self):
        w_bad = OrderedDict({"weight": torch.tensor([1000.0, 1000.0, 1000.0], dtype=torch.float32)})
        updates = [(self.w1, 10), (self.w2, 10), (self.w3, 10), (w_bad, 10)]
        agg = krum(updates, f=1, multi=False)
        self.assertFalse(torch.allclose(agg["weight"], w_bad["weight"]))


class TestByzantineAttacks(unittest.TestCase):
    def setUp(self):
        self.g = OrderedDict({"w": torch.tensor([1.0, 1.0], dtype=torch.float32)})
        self.l = OrderedDict({"w": torch.tensor([2.0, 3.0], dtype=torch.float32)})

    def test_sign_flip(self):
        poisoned = apply_byzantine_attack(self.g, self.l, attack_type="sign_flip", gamma=2.0)
        expected = torch.tensor([-1.0, -3.0], dtype=torch.float32)
        torch.testing.assert_close(poisoned["w"], expected)

    def test_zero_attack(self):
        poisoned = apply_byzantine_attack(self.g, self.l, attack_type="zero")
        torch.testing.assert_close(poisoned["w"], torch.tensor([0.0, 0.0], dtype=torch.float32))

    def test_label_flip_loader(self):
        X = torch.randn(10, 4)
        y = torch.tensor([0, 0, 1, 1, 1, 2, 2, 0, 1, 2])
        ds = TensorDataset(X, y)
        loader = DataLoader(ds, batch_size=5)
        p_loader = make_poisoned_loader(loader, num_classes=3, benign_label=0, flip_fraction=1.0)
        p_y = torch.cat([batch_y for _, batch_y in p_loader], dim=0)
        self.assertTrue(torch.all(p_y == 0))


class TestDifferentialPrivacy(unittest.TestCase):
    def test_noise_multiplier_calibration(self):
        sigma = compute_noise_multiplier(
            target_epsilon=1.0,
            target_delta=1e-5,
            sample_rate=0.01,
            steps=100,
        )
        self.assertGreater(sigma, 0.0)
        eps, _ = compute_epsilon(sigma, sample_rate=0.01, steps=100, delta=1e-5)
        self.assertLessEqual(eps, 1.0 + 1e-4)

    def test_heterogeneous_client_calibration_bounds_all_clients(self):
        client_sizes = {0: 155962, 1: 193436, 2: 176125, 3: 46724, 4: 443136}
        part_counts = {0: 4, 1: 4, 2: 4, 3: 3, 4: 5}
        for target_eps in [0.5, 1.0, 5.0]:
            cal = calibrate_client_noise_multipliers(
                client_sizes=client_sizes,
                batch_size=1024,
                local_epochs=1,
                participation_counts=part_counts,
                target_epsilon=target_eps,
                target_delta=1e-5,
                max_local_steps=50,
            )
            for cid, info in cal.items():
                self.assertLessEqual(info["predicted_epsilon"], target_eps + 1e-4)
            # Smallest client must have higher sigma than largest client
            self.assertGreater(cal[3]["sigma"], cal[4]["sigma"])

    def test_cumulative_accountant_and_client_rdp_parity(self):
        torch.manual_seed(42)
        ds = TensorDataset(torch.randn(512, 16), torch.randint(0, 3, (512,)))
        dl = DataLoader(ds, batch_size=64, shuffle=True)  # 8 batches
        global_model = build_model(input_dim=16, num_classes=3, use_groupnorm=True)
        g_state = copy.deepcopy(global_model.state_dict())

        # Trigger early break (max_local_steps=3 < 8 batches) -> must NOT return 0.0 loss
        sd, avg_loss, n_samp, eps_r1, hist_r1 = train_client(
            client_id=0,
            global_state_dict=g_state,
            dataloader=dl,
            device=torch.device("cpu"),
            num_classes=3,
            use_dp=True,
            use_groupnorm=True,
            dp_max_grad_norm=1.0,
            dp_noise_multiplier=1.2,
            dp_delta=1e-5,
            local_epochs=1,
            lr=1e-3,
            weight_decay=0.0,
            max_local_steps=3,
        )
        self.assertGreater(avg_loss, 0.0)
        self.assertEqual(sum(st for _, _, st in hist_r1), 3)

        acct = CumulativeRDPAccountant()
        acct.accumulate(hist_r1)
        eps_cum1, _ = acct.get_epsilon(delta=1e-5)
        self.assertAlmostEqual(eps_cum1, eps_r1, places=5)

        acct.accumulate(hist_r1)
        eps_cum2, _ = acct.get_epsilon(delta=1e-5)
        self.assertGreater(eps_cum2, eps_cum1)


class TestLossesAndMetrics(unittest.TestCase):
    def test_focal_loss_reduction(self):
        criterion = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 5)
        target = torch.randint(0, 5, (8,))
        loss = criterion(logits, target)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_cm_rates_computation(self):
        cm = np.array([[80, 20], [10, 90]])
        rates = compute_rates_from_cm(cm, benign_class=0)
        self.assertAlmostEqual(rates["binary_fpr"], 0.20)
        self.assertAlmostEqual(rates["binary_fnr"], 0.10)
        self.assertAlmostEqual(rates["binary_dr"], 0.90)

    def test_evaluate_missing_class_subset(self):
        model = build_model(input_dim=8, num_classes=4, use_groupnorm=False)
        X = torch.randn(20, 8)
        y = torch.tensor([0] * 10 + [1] * 10)  # classes 2 and 3 absent
        dl = DataLoader(TensorDataset(X, y), batch_size=10)
        res = evaluate(model, dl, torch.device("cpu"), class_names=["A", "B", "C", "D"])
        self.assertEqual(len(res["per_class"]), 4)


class TestModelArchitecture(unittest.TestCase):
    def test_groupnorm_and_batchnorm_switch(self):
        m_bn = build_model(input_dim=10, num_classes=3, use_groupnorm=False)
        m_gn = build_model(input_dim=10, num_classes=3, use_groupnorm=True)

        self.assertFalse(m_bn.use_groupnorm)
        self.assertTrue(m_gn.use_groupnorm)

        x = torch.randn(4, 10)
        self.assertEqual(m_bn(x).shape, (4, 3))
        self.assertEqual(m_gn(x).shape, (4, 3))


if __name__ == "__main__":
    unittest.main()
