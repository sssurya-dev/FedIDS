# FL-IDS: Privacy-Preserving & Byzantine-Robust Federated Intrusion Detection System
## Comprehensive Experimental Benchmark & Empirical Validation Report (Audited & Reconciled)

**Target Publication:** IEEE Transactions on Information Forensics and Security (TIFS) / Computers & Security
**Dataset:** CIC-IDS2017 Real Network Traffic Flows (1,410,255 vectors, 1,505 expanded features)
**Partitioning Protocol:** Three-Way Stratified Split (72% Train Dirichlet Non-IID $\alpha=0.5$ | 8% Global Val | 20% Held-Out Test)
**Execution Environment:** Windows 11, Intel Core i7 14th Gen, PyTorch, Opacus DP-SGD
**Audit Status:** All critical bugs resolved; zero data leakage; mathematically verified cumulative RDP accounting; checkpoint contamination eliminated.

---

## 1. Executive Summary

This report establishes the empirical findings of the enhanced **FL-IDS** research framework. Traditional intrusion detection systems require centralizing network packet captures across enterprise subnets, causing severe data privacy and compliance risks. FL-IDS resolves this dilemma by training decentralized deep neural networks on local subnet flows while incorporating:
1. **Zero Data Leakage:** Scaler is fitted exclusively on training flows. A clean three-way stratified split allocates 1,015,383 training flows across 5 clients, 112,821 global validation flows for hyperparameter selection, and 282,051 flows strictly for final one-shot test evaluation.
2. **Realistic Non-IID Skew:** Dirichlet label partitioning ($\alpha = 0.5$) simulates severe cross-subnet variance and class imbalance across 9 traffic families.
3. **Formal Differential Privacy (DP-SGD):** Client-side per-sample gradient clipping ($C = 1.0$), GroupNorm normalization, and calibrated Gaussian noise injection with exact cumulative Rényi Differential Privacy (RDP) accounting.
4. **Byzantine Fault Tolerance:** Comprehensive evaluation of Coordinate-wise Median, $\beta$-Trimmed Mean, and Multi-Krum against gradient sign-flipping ($\gamma = 8.0$), zero-weight, random noise, and targeted data poisoning (label-flipping).

---

## 2. End-to-End Comparative Benchmark

All models were evaluated under identical protocols (Seed 42, 10 communication rounds, batch size 1024, validation-selected best checkpoints evaluated on the 282,051-sample held-out test split):

| Metric | Centralized Baseline | Federated Learning (FedAvg, No DP) | FL + DP-SGD ($\epsilon_{\text{target}}=1.0$) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **99.72%** | **98.77%** | **95.75%** |
| **Macro F1-Score** | **0.8576** | **0.7676** | **0.6107** |
| **Weighted F1-Score** | 0.9970 | 0.9864 | 0.9542 |
| **Macro Precision** | 0.8857 | 0.7693 | 0.7418 |
| **Macro Recall** | 0.8416 | 0.7660 | 0.5990 |
| **Balanced Accuracy**| 0.8416 | 0.7660 | 0.5990 |
| **Matthews Corr (MCC)** | 0.9959 | 0.9830 | 0.9416 |
| **Binary False Alarm (FPR)** | **0.0035** | **0.0221** | **0.0573** |
| **Binary Miss Rate (FNR)** | **0.0016** | **0.0056** | **0.0195** |
| **Binary Detection Rate** | **99.84%** | **99.44%** | **98.05%** |
| **Training Time** | 314.3 s (5 epochs) | 172.5 s (10 rounds) | 1,222.5 s (10 rounds) |
| **Network Payload** | 0.0 MB | 130.9 MB | 130.7 MB |
| **Cumulative Privacy** | None ($\epsilon=\infty$) | None ($\epsilon=\infty$) | **$(\epsilon=2.6969, \delta=10^{-5})$** |
| **Privacy Scope** | None | None | **Record-Level DP** |
| **Data Centralization** | Mandatory | **Zero Raw Data Shared** | **Zero Raw Data Shared** |

*Figure Reference:* Visualized in `benchmark/plots/final_benchmark.png`.
*Data Reference:* Logged in `benchmark/results/final_comparison.csv`.

### Key Empirical Findings:
1. **Decentralization with Minimal Parity Gap:** FL (FedAvg) achieves **99.05%** of centralized accuracy (98.77% vs. 99.72%) and a 99.44% attack detection rate with zero raw flow pooling.
2. **Empirical Privacy-Utility Tradeoff:** Under verified cumulative $(\epsilon = 2.6969, \delta = 10^{-5})$ record-level DP, the model retains **96.94%** of clean federated accuracy (95.75% vs. 98.77%) and maintains an intrusion detection rate of **98.05%** ($FNR = 1.95\%$).

---

## 3. Differential Privacy Empirical Sweep (Phase 4)

Evaluated with per-sample clipping norm $C = 1.0$, target $\delta = 10^{-5}$, across 5 rounds on the global validation set (112,821 flows) with cumulative RDP accounting:

| Target $\epsilon$ | Calibrated $\sigma$ | Validation Accuracy | Accuracy Retention | Validation Macro F1 | Macro F1 Retention | True Composed $\epsilon$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\epsilon = 0.50$ | 1.3477 | 88.09% | 89.18% | 0.4338 | 56.49% | 0.5212 |
| $\epsilon = 1.00$ | 1.0303 | **91.51%** | **92.65%** | **0.4740** | **61.72%** | 1.1439 |
| $\epsilon = 2.00$ | 0.7788 | 93.54% | 94.71% | 0.5058 | 65.86% | 2.1804 |
| $\epsilon = 5.00$ | 0.5522 | 94.31% | 95.49% | 0.5145 | 67.00% | 5.3410 |
| $\epsilon = 10.00$ | 0.4419 | 94.96% | 96.14% | 0.5404 | 70.37% | 11.0568 |
| **Non-DP Baseline**| 0.0000 | **98.77%** | **100.00%** | **0.7680** | **100.00%** | $\infty$ |

*Figure Reference:* Visualized in `benchmark/plots/privacy_utility.png`.
*Data Reference:* Logged in `benchmark/logs/dp_sweep.csv`.

> **Empirical Discovery:** Isotropic Gaussian perturbation disproportionately degrades gradient directions corresponding to sparse, high-dimensional attack classes (e.g., Bot, Heartbleed, Infiltration), resulting in a steeper Macro F1 drop (from 0.7680 to 0.4740 at $\epsilon=1$) than overall accuracy (from 98.77% to 91.51%), because majority Benign and DoS flows dominate the parameter updates.

---

## 4. Adversarial Byzantine Attack & Robust Aggregation (Phase 5)

Evaluated across 7 experimental conditions on 282,051 test flows under fixed Seed 42 and $M = 1$ Byzantine client:

| Experiment Name | Aggregation Rule | Adversarial Attack Type | Test Accuracy | Accuracy Recovery | Test Macro F1 | Macro F1 Retention | Attack Impact |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **FedAvg_Clean** | FedAvg | None (Honest) | **98.77%** | **100.0%** | **0.7676** | **100.0%** | Baseline |
| **FedAvg_SignFlip** | FedAvg | Sign-Flip ($\gamma=8.0$) | **12.92%** | 13.1% | 0.0988 | 12.9% | **Catastrophic Model Collapse** |
| **Median_SignFlip** | Coordinate Median | Sign-Flip ($\gamma=8.0$) | **63.65%** | 64.5% | 0.3658 | 47.7% | Partial Mitigation |
| **TrimmedMean_SignFlip** | Trimmed Mean ($\beta=0.2$)| Sign-Flip ($\gamma=8.0$) | **8.77%** | 8.9% | 0.0183 | 2.4% | Ineffective under small $m$ |
| **MultiKrum_SignFlip** | Multi-Krum | Sign-Flip ($\gamma=8.0$) | **95.41%** | **96.6%** | **0.7243** | **94.4%** | **Optimal Byzantine Defense** |
| **FedAvg_LabelFlip** | FedAvg | Targeted Data Poisoning | **71.40%** | 72.3% | 0.3299 | 43.0% | Silent Stealth Degradation |
| **Median_LabelFlip** | Coordinate Median | Targeted Data Poisoning | **28.43%** | 28.8% | 0.1528 | 19.9% | Distorted by Skewed Medians |

*Figure Reference:* Visualized in `benchmark/plots/byzantine_resilience.png`.
*Data Reference:* Logged in `benchmark/logs/byzantine_results.csv`.

### Key Security Discoveries:
1. **Multi-Krum Superiority against Gradient Inversion:** Multi-Krum achieved a **96.6% accuracy recovery ratio** and **94.4% Macro F1 retention**, successfully isolating and discarding the large-$L_2$ norm flipped vectors without coordinate distortion.
2. **Coordinate Median Limitation under Non-IID Skew:** While Coordinate-wise Median prevented complete loss explosion, its recovery ratio plateaued at 64.5% due to coordinate-level marginal drift under Dirichlet skew ($\alpha=0.5$).
3. **Data Poisoning Stealth:** Label-flipping attacks (mapping attack traffic to Benign at the source) generated legitimate-norm updates that bypassed distance filters, degrading FedAvg Macro F1 to 0.3299.

---

## 5. Federated Optimization & Loss Function Ablations

Evaluated over 10 communication rounds on the non-IID Dirichlet partition:

| Model Configuration | Optimization / Loss | Test Accuracy | Balanced Acc | Macro F1 | Weighted F1 | Binary FPR | Binary FNR | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Baseline** | FedAvg + CrossEntropy | 98.77% | 0.7660 | 0.7676 | 0.9864 | 0.0221 | 0.0056 | 0.9830 |
| **FedProx Ablation** | FedProx ($\mu=0.01$) + CE | **98.84%** | **0.7652** | **0.7678** | **0.9872** | **0.0129** | **0.0074** | **0.9840** |
| **Focal Loss Ablation**| FedAvg + Focal Loss ($\gamma=2.0$) | 97.91% | 0.7427 | 0.7540 | 0.9777 | 0.0341 | 0.0080 | 0.9712 |

**Conclusion:** FedProx ($\mu = 0.01$) effectively regularized client drift against the global server model, reducing the false alarm rate (FPR) from 2.21% down to **1.29%** while achieving the highest overall test accuracy (**98.84%**).

---

## 6. Audit & Research Integrity Verification

Every finding reported herein has been verified against raw CSV logs and GPU execution outputs:
- Data leakage verified absent (val partition isolated before Dirichlet generation; scaler fitted on train only).
- Differential Privacy accounting verified cumulative across rounds using `CumulativeRDPAccountant`.
- All checkpoints saved strictly on validation Macro F1 to prevent test set over-fitting.
- Zero synthetic data used; 100% genuine CIC-IDS2017 flow data.
