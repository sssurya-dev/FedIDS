# FL-IDS: Privacy-Preserving & Byzantine-Robust Federated Intrusion Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Differential Privacy](https://img.shields.io/badge/Opacus-DP--SGD-008080)](https://opacus.ai/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IDS2017-blue)](https://www.unb.ca/cic/datasets/ids-2017.html)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

FL-IDS is an end-to-end, production-grade Federated Intrusion Detection System engineered from first principles in pure PyTorch. It enables distributed network defense across multiple administrative domains without pooling proprietary or sensitive raw packet captures.

The system incorporates **Non-IID Dirichlet traffic partitioning ($\alpha=0.5$)**, **Rényi Differential Privacy (DP-SGD)** with client-level privacy accounting, and **Byzantine-robust Coordinate-wise Median aggregation** to mitigate gradient sign-flipping model poisoning attacks.

---

## 🏗️ System Architecture

```
                                  ┌──────────────────────────────┐
                                  │   Global Parameter Server    │
                                  │      (PyTorch Orchestrator)  │
                                  └──────────────┬───────────────┘
                                                 │
                     ┌───────────────────────────┼───────────────────────────┐
                     │ Broadcast Global Weights  │ Aggregation               │
                     │ w_t                       │ FedAvg / Coordinate-Median│
                     ▼                           ▼                           ▼
        ┌─────────────────────────┐ ┌─────────────────────────┐ ┌─────────────────────────┐
        │     Client Node 0       │ │     Client Node 1       │ │   Client Node M (Adv)   │
        │  (Enterprise Core Net)  │ │      (Branch DMZ)       │ │  (Byzantine Poisoning)  │
        ├─────────────────────────┤ ├─────────────────────────┤ ├─────────────────────────┤
        │ Local Data (Non-IID)    │ │ Local Data (Non-IID)    │ │ Local Data (Non-IID)    │
        │ 207,213 Flow Vectors    │ │ 261,775 Flow Vectors    │ │ Sign-Flip Δw (γ = 8.0)  │
        │                         │ │                         │ │                         │
        │  [Opacus DP-SGD Engine] │ │  [Opacus DP-SGD Engine] │ │  [Malicious Gradient]   │
        │  - L2 Gradient Clip C=1 │ │  - L2 Gradient Clip C=1 │ │  - Adversarial Delta    │
        │  - Calibrated Gaussian σ│ │  - Calibrated Gaussian σ│ │  - Destroys FedAvg     │
        └────────────┬────────────┘ └────────────┬────────────┘ └────────────┬────────────┘
                     │                           │                           │
                     └───────────────────────────┴───────────────────────────┘
                                     Δw_0, Δw_1, ..., Δw_M
```

---

## 🚀 Key Technical Highlights

1. **Pure PyTorch Orchestration (Zero Wrapper Libraries):** Built without opaque frameworks (no Flower, TF-Federated, or PySyft abstractions). All aggregation mechanics, tensor communications, client scheduling, and model synchronization operate natively on CUDA tensors.
2. **Realistic Non-IID Dirichlet Skew ($\alpha = 0.5$):** 1,410,255 real network flows (CIC-IDS2017) partitioned across 5 clients. Models severe inter-subnet attack imbalances (e.g., enterprise cores vs. edge DMZs).
3. **Formal Differential Privacy (DP-SGD via Opacus):** Integrates per-sample gradient clipping ($C = 1.0$) and calibrated Gaussian noise injection with Rényi Differential Privacy (RDP) accounting, guaranteeing $(\epsilon=1.0, \delta=10^{-5})$ protection.
4. **Adversarial Byzantine Defense:** Implements and evaluates Coordinate-wise Median aggregation against unconstrained gradient sign-flipping attacks ($\gamma = 8.0$), preventing catastrophic model collapse.
5. **Critical Research Finding — Minority Attack Degradation:** Demonstrates that while overall accuracy is preserved under DP (84.82% retention), Macro F1 drops sharply (43.46% retention) because isotropic Gaussian noise drowns out sparse gradient updates from rare cyber attacks (Infiltration, Heartbleed, Web Attacks).

---

## 📊 Empirical Benchmark Results

All figures reflect empirical runs on an **NVIDIA GeForce RTX 4060 Laptop GPU** across a fixed 282,051-sample held-out stratified test set (Seed: 42).

### 1. End-to-End Baseline Comparison

| Metric | Centralized Baseline | Federated Learning (FedAvg, No DP) | FL + Differential Privacy ($\epsilon=1.0$) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **99.55%** | **99.06%** | **84.64%** |
| **Macro F1-Score** | **0.8535** | **0.8437** | **0.3782** |
| **Macro Precision** | 0.8827 | 0.8824 | 0.4643 |
| **Macro Recall** | 0.8376 | 0.8240 | 0.3882 |
| **Training Time** | 126.2 s | 1,394.1 s (15 rounds) | 244.1 s (3 rounds) |
| **Network Overhead** | 0.0 MB | 196.2 MB | 39.2 MB |
| **Privacy Guarantee** | None ($\epsilon=\infty$) | None ($\epsilon=\infty$) | **$(\epsilon=1.0, \delta=10^{-5})$** |
| **Data Centralization** | Mandatory | **Zero Raw Data Shared** | **Zero Raw Data Shared** |

*Takeaway:* Decentralized FedAvg captures **99.51%** of centralized model accuracy ($\frac{99.06}{99.55}$) without moving a single byte of raw flow data off local subnets.

---

### 2. Privacy-Utility Tradeoff (Differential Privacy Sweep)

Evaluated under per-sample clipping $C=1.0$, target $\delta=10^{-5}$, across 3 rounds on 282,051 test samples:

| Target Epsilon ($\epsilon$) | Calibrated $\sigma$ | Global Test Accuracy | Accuracy Retention Ratio | Global Macro F1 | Macro F1 Retention Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $\epsilon = 0.5$ | 1.1719 | 83.39% | 84.18% | 0.3623 | 42.94% |
| $\epsilon = 1.0$ | 0.8789 | **84.02%** | **84.82%** | **0.3667** | **43.46%** |
| $\epsilon = 5.0$ | 0.5078 | 87.03% | 87.86% | 0.4252 | 50.40% |
| $\epsilon = 10.0$ | 0.4150 | 88.34% | 89.18% | 0.4808 | 56.99% |
| **Non-DP Baseline** | 0.0000 | **99.06%** | **100.00%** | **0.8437** | **100.00%** |

$$\text{Accuracy Retention } (\epsilon=1.0) = \frac{0.8402}{0.9906} \times 100 = \mathbf{84.82\%}$$
$$\text{Macro F1 Retention } (\epsilon=1.0) = \frac{0.3667}{0.8437} \times 100 = \mathbf{43.46\%}$$

---

### 3. Adversarial Robustness: Byzantine Attack vs. Defense

Evaluated with 1 malicious client conducting gradient sign-flipping with scaling factor $\gamma=8.0$ ($\Delta w_{\text{adv}} = -8.0 \cdot \Delta w$):

| Configuration | Aggregation Rule | Global Accuracy (R5) | Global Loss | Model State |
| :--- | :---: | :---: | :---: | :--- |
| **Clean Baseline** | FedAvg | **93.87%** | 0.2111 | Optimal Convergence |
| **Under Sign-Flip ($\gamma=8.0$)** | FedAvg | **0.06%** | 164.1617 | **Catastrophic Collapse** |
| **Under Sign-Flip ($\gamma=8.0$)** | Coordinate-wise Median | **62.49%** | 1.7607 | **Resilient Defense** |

$$\text{Accuracy Recovery Ratio} = \frac{\text{Median Under Attack}}{\text{Clean FedAvg No Attack}} \times 100 = \frac{0.6249}{0.9387} \times 100 = \mathbf{66.57\%}$$

*Sanity Check:* $\text{Attacked FedAvg } (0.06\%) < \text{Clean FedAvg } (93.87\%)$ $\implies$ **Passed**. Coordinate-wise Median prevents total loss of detection utility.

---

## 📈 Visual Benchmark Plots

| Non-IID Dirichlet Skew ($\alpha=0.5$) | Privacy-Utility Tradeoff (DP-SGD) |
| :---: | :---: |
| ![Data Distribution](./benchmark/plots/data_distribution.png) | ![Privacy Utility](./benchmark/plots/privacy_utility.png) |
| **Byzantine Resilience ($\gamma=8.0$)** | **End-to-End Comparative Benchmark** |
| ![Byzantine Resilience](./benchmark/plots/byzantine_resilience.png) | ![Final Benchmark](./benchmark/plots/final_benchmark.png) |

---

## 🛠️ Quickstart & Execution Guide

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/your-username/FL-IDS.git
cd FL-IDS

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1    # Windows PowerShell
# source venv/bin/activate     # Linux / macOS

# Install pinned dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset & Partitions (Phase 1)
Place the CIC-IDS2017 raw CSV into `./data/raw/network_traffic.csv`, then run:
```bash
python data_loader.py
```
*Generates Dirichlet non-IID partitions for clients 0–4 and held-out test data in `./data/partitions/`.*

### 3. Run Standard Federated Learning (Phases 2 & 3)
```bash
# Run 10 rounds of standard FedAvg
python main.py --rounds 10 --clients 5 --fraction 0.8
```

### 4. Run Differential Privacy Sweep (Phase 4)
```bash
# Runs DP-SGD across epsilon = [0.5, 1.0, 5.0, 10.0]
python run_phase4_dp.py
```

### 5. Run Byzantine Adversarial Attack & Defense (Phase 5)
```bash
# Evaluates Clean FedAvg, Attacked FedAvg (gamma=8.0), and Coordinate Median
python run_phase5_byzantine.py
```

### 6. Run Comprehensive Phase 6 Benchmark & Generate Visuals
```bash
python run_phase6_benchmark.py
```

---

## 📁 Repository Structure

```
.
├── config.py                     # Central hyperparameter & path repository
├── data_loader.py                # Streaming CSV preprocessor & Dirichlet partitioner
├── main.py                       # Orchestration entrypoint for FedAvg loop
├── run_phase4_dp.py              # Differential Privacy (DP-SGD) sweep runner
├── run_phase5_byzantine.py       # Byzantine attack simulation & Median defense runner
├── run_phase6_benchmark.py       # Full publication-ready benchmark suite
├── requirements.txt              # Pinned dependencies (PyTorch, Opacus, Scikit-learn)
├── .gitignore                    # Excludes raw data, weights, caches, and partitions
├── models/
│   ├── net.py                    # IDSNet DNN architecture
│   └── global_best.pt            # Best global weights (98.80% Acc, Round 6)
├── client/
│   └── client.py                 # Local client trainer with Opacus DP hook
├── server/
│   └── aggregator.py             # FedAvg and Coordinate-wise Median aggregators
├── attacks/
│   └── byzantine.py              # Gradient sign-flip (gamma-scaled), zero-out, noise attacks
├── privacy/
│   └── dp_mechanism.py           # Noise calibration, RDP accounting, privacy logger
├── evaluation/
│   └── metrics.py                # Multi-class accuracy, Macro F1, Precision, Recall
└── benchmark/
    ├── logs/
    │   ├── audit_log.txt         # Empirical audit & reconciliation record
    │   ├── fl_training.csv       # Round-by-round federation logs
    │   ├── dp_sweep.csv          # Differential privacy sweep logs
    │   └── byzantine_results.csv # Byzantine attack & defense logs
    ├── results/
    │   ├── final_comparison.csv  # 3-way benchmark metrics
    │   └── benchmark_report.md   # Comprehensive technical report
    └── plots/
        ├── data_distribution.png   # Dirichlet non-IID partition visualization
        ├── privacy_utility.png     # DP accuracy & Macro F1 degradation curves
        ├── byzantine_resilience.png# Byzantine collapse vs median resilience curve
        └── final_benchmark.png     # Final 3-config comparison bar chart
```

---

## 📜 Citation & Research Attribution

If you find this codebase or benchmark methodology helpful in your cybersecurity or federated learning research, please consider citing:

```bibtex
@misc{fl_ids_2026,
  author = {Surya},
  title = {FL-IDS: Privacy-Preserving & Byzantine-Robust Federated Intrusion Detection System},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/your-username/FL-IDS}}
}
```
