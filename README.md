# FL-IDS: Privacy-Preserving & Byzantine-Robust Federated Intrusion Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Differential Privacy](https://img.shields.io/badge/Opacus-DP--SGD-008080)](https://opacus.ai/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IDS2017-blue)](https://www.unb.ca/cic/datasets/ids-2017.html)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

FL-IDS is an end-to-end, privacy-preserving, and Byzantine-robust Federated Intrusion Detection System implemented from first principles in pure PyTorch. The system enables collaborative network traffic anomaly detection across distributed enterprise subnets without centralizing proprietary or sensitive raw packet captures.

---

## Overview

### The Problem
Traditional Network Intrusion Detection Systems (NIDS) depend on centralizing network traffic captures across all enterprise subnets into a single server for model training. This poses severe data privacy, compliance (e.g., GDPR, HIPAA), and proprietary security risks. Conversely, training isolated local intrusion detection models leaves individual subnets blind to novel multi-vector attack campaigns observed elsewhere in the network.

### The Solution
FL-IDS resolves this dilemma through collaborative federated optimization:
- **Zero Raw Data Sharing:** Clients train local deep neural networks on their local network flows and transmit only model parameter deltas to the central aggregation server.
- **Realistic Heterogeneity:** Network traffic is partitioned using a Dirichlet distribution ($\alpha = 0.5$) across 5 client nodes, reflecting genuine cross-subnet label skew and class imbalance.
- **Formal Privacy Guarantees:** Integrates client-side Differential Privacy (DP-SGD) with Rényi Differential Privacy (RDP) accounting, preventing model inversion and membership inference attacks.
- **Adversarial Fault Tolerance:** Implements Coordinate-wise Median aggregation to defend against Byzantine model poisoning (such as gradient sign-flipping).

---

## Implemented Features

- **Pure PyTorch Architecture:** Built without high-level federated wrappers (no Flower, TF-Federated, or PySyft). All tensor communications, client scheduling, gradient updates, and aggregation rules operate natively in PyTorch.
- **Out-of-Core Streaming Preprocessor:** Two-pass chunked CSV pipeline (`data_loader.py`) capable of processing multi-gigabyte flow datasets (1.41M records, 1,505 expanded features) with bounded RAM usage.
- **Dirichlet Non-IID Partitioning:** Parameterized Dirichlet skew ($\alpha = 0.5$) simulating realistic variance across subnets (e.g., DMZ vs. Internal Corporate LAN).
- **Client Differential Privacy (DP-SGD):** Opacus-powered per-sample gradient clipping ($C = 1.0$) and calibrated Gaussian noise injection with exact $(\epsilon, \delta)$-DP budget tracking.
- **Byzantine Attack & Defense Suite:**
  - Attacks: Gradient sign-flipping with scaling factor $\gamma$, zero-weight uploads, and Gaussian noise corruption.
  - Defenses: Coordinate-wise Median aggregation in float64 precision.
- **Comprehensive Benchmark Suite:** Evaluation reporting Accuracy, Macro F1, Precision, Recall, Confusion Matrices, training time, and communication overhead in megabytes.

---

## How It Works

### System Architecture

```text
                               ┌─────────────────────────────┐
                               │   Global Parameter Server   │
                               │    - Client Scheduler       │
                               │    - FedAvg / Median Agg    │
                               │    - Global Evaluator       │
                               └──────────────┬──────────────┘
                                              │
                    ┌─────────────────────────┼─────────────────────────┐
                    │ Broadcast Global State  │ Aggregated Model        │
                    │ w_t                     │ Update w_{t+1}          │
                    ▼                         ▼                         ▼
       ┌────────────────────────┐┌────────────────────────┐┌────────────────────────┐
       │     Client Node 0      ││     Client Node 1      ││  Client Node M (Adv)   │
       │ (Enterprise Core Net)  ││      (Branch DMZ)      ││ (Byzantine Adversary)  │
       ├────────────────────────┤├────────────────────────┤├────────────────────────┤
       │ Local Partition        ││ Local Partition        ││ Local Partition        │
       │ 207,213 Flow Vectors   ││ 261,775 Flow Vectors   ││ Sign-Flip Update       │
       │                        ││                        ││ Δw_adv = -γ · Δw       │
       │ [Opacus DP-SGD Engine] ││ [Opacus DP-SGD Engine] ││                        │
       │ - Per-sample clip C=1  ││ - Per-sample clip C=1  ││ [Poisoned Weights]     │
       │ - Calibrated noise σ   ││ - Calibrated noise σ   ││ Destroys FedAvg        │
       └───────────┬────────────┘└───────────┬────────────┘└───────────┬────────────┘
                   │                         │                         │
                   └─────────────────────────┴─────────────────────────┘
                               Δw_0, Δw_1, ..., Δw_M
```

### Execution Workflow
1. **Initialization:** The server initializes the `IDSNet` architecture and broadcasts initial weights $w_0$.
2. **Client Selection:** A fraction $C$ of clients ($C = 0.8$, 4 out of 5 clients) are sampled per round.
3. **Local Training:** Participating clients train locally for $E$ epochs on their non-IID partition. If DP is enabled, per-sample clipping ($C=1.0$) and Gaussian perturbation are applied.
4. **Adversarial Simulation:** If Byzantine testing is active, malicious clients corrupt their weight delta (e.g., $\Delta w = -8.0 \cdot \Delta w_{\text{benign}}$).
5. **Server Aggregation:**
   - **Standard:** Federated Averaging (`FedAvg`) weights updates proportionally to client sample counts:
     $$w_{t+1} = \sum_{k \in S_t} \frac{n_k}{\sum_j n_j} w_{t+1}^k$$
   - **Robust:** Coordinate-wise Median evaluates each parameter coordinate independently:
     $$w_{t+1}[i] = \text{median}\left(\{w_{t+1}^k[i]\}_{k \in S_t}\right)$$
6. **Evaluation:** The server tests the updated global weights on a held-out, stratified test set of 282,051 flows.

---

## Technology Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core development |
| **Deep Learning** | PyTorch (torch, torchvision) | Neural network architecture, tensor operations, CUDA execution |
| **Differential Privacy** | Opacus (v1.6.0) | DP-SGD per-sample gradient clipping & Rényi DP accounting |
| **Data Processing** | NumPy, Pandas | Out-of-core streaming CSV ingestion & array manipulation |
| **Machine Learning** | Scikit-learn | Data scaling, label encoding, and classification metrics |
| **Visualization** | Matplotlib, Seaborn | Publication-quality benchmark and distribution figures |
| **Progress & Utils** | TQDM, SciPy | Progress logging and numerical utilities |
| **Target Dataset** | CIC-IDS2017 | Real-world benign and network attack traffic flows |

---

## Project Structure

```text
.
├── config.py                     # Central configuration: hyperparameters, paths, flags
├── data_loader.py                # Streaming CSV preprocessor & Dirichlet partitioner
├── main.py                       # CLI entrypoint for standard & robust federation loops
├── run_phase4_dp.py              # Differential Privacy (DP-SGD) evaluation sweep
├── run_phase5_byzantine.py       # Byzantine attack simulation & Median defense runner
├── run_phase6_benchmark.py       # Phase 6 benchmark runner (delegates to benchmark suite)
├── requirements.txt              # Pinned Python package dependencies
├── .env.example                  # Environment configuration template
├── .gitignore                    # Exclusion rules for datasets, weights, caches, and logs
├── LICENSE                       # MIT License
├── models/
│   ├── __init__.py
│   └── net.py                    # IDSNet 3-layer deep feedforward network architecture
├── client/
│   ├── __init__.py
│   └── client.py                 # Local client trainer with Opacus DP-SGD engine hook
├── server/
│   ├── __init__.py
│   └── aggregator.py             # FedAvg and Coordinate-wise Median aggregators
├── attacks/
│   ├── __init__.py
│   └── byzantine.py              # Byzantine attacks (scaled sign-flip, zero-out, noise)
├── privacy/
│   ├── __init__.py
│   └── dp_mechanism.py           # Noise calibration and Rényi DP accountant helpers
├── evaluation/
│   ├── __init__.py
│   └── metrics.py                # Multi-class evaluation (Accuracy, F1, Precision, Recall)
├── benchmark/
│   ├── __init__.py
│   ├── run_benchmark.py          # 3-way comparative benchmark runner
│   ├── logs/
│   │   ├── audit_log.txt         # Comprehensive empirical audit log
│   │   ├── fl_training.csv       # Federation round-by-round logs
│   │   ├── dp_sweep.csv          # DP epsilon sweep logs with Macro F1
│   │   └── byzantine_results.csv # Adversarial run logs
│   ├── results/
│   │   ├── final_comparison.csv  # Final comparative benchmark metrics
│   │   └── benchmark_report.md   # Audited benchmark report
│   └── plots/
│       ├── data_distribution.png   # Non-IID Dirichlet distribution visualization
│       ├── privacy_utility.png     # Privacy-utility tradeoff curves
│       ├── byzantine_resilience.png# Byzantine collapse vs median resilience curve
│       └── final_benchmark.png     # Publication-ready comparative bar chart
└── data/
    ├── raw/                      # Raw dataset directory (.gitkeep)
    └── partitions/               # Dirichlet partition cache (.gitkeep)
```

---

## Requirements

- **Operating System:** Windows 10/11, Linux (Ubuntu 20.04+), or macOS
- **Python Version:** Python 3.10, 3.11, or 3.12
- **Hardware Requirements:**
  - **GPU (Recommended):** NVIDIA GPU with CUDA 12+ support (benchmarked on NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM).
  - **CPU:** Execution on CPU is supported automatically when CUDA is unavailable.
  - **RAM:** Minimum 8 GB for partitioned training; 16 GB+ recommended for raw CSV preprocessing.
  - **Storage:** ~1.5 GB for preprocessed `.npz` partition files; ~5 GB additional if ingesting raw CIC-IDS2017 CSV files.

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/sssurya-dev/fl-ids-federated-intrusion-detection.git
cd fl-ids-federated-intrusion-detection
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Environment Configuration

Configuration in FL-IDS is driven centrally via `config.py` and CLI arguments. Optional environment overrides can be specified via `.env`:

```bash
# Optional: create a local .env from the template
cp .env.example .env
```

Available variables in `.env.example`:
- `PYTHONHASHSEED=42` — Enforces deterministic hashing across Python runs.
- `CUDA_VISIBLE_DEVICES=0` — Selects specific GPU device.
- `FL_LOG_LEVEL=INFO` — Controls console logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`).

*Note: No external API keys or third-party service credentials are required.*

---

## Usage

### 1. Data Ingestion & Dirichlet Partitioning (Phase 1)
If raw CSV flows are available, place the CSV at `data/raw/network_traffic.csv` and generate non-IID partitions:
```bash
python data_loader.py
```
*Creates 5 Dirichlet-partitioned client files and 1 held-out test set in `data/partitions/`.*

### 2. Fast Demonstration Run (3 Rounds)
Run a quick federation loop to verify CUDA setup and model training:
```bash
python main.py --rounds 3 --clients 5 --fraction 0.8
```

### 3. Full Standard Federation (15 Rounds)
Run the full FedAvg loop on non-IID data:
```bash
python main.py --rounds 15 --clients 5 --fraction 0.8
```

### 4. Differential Privacy Evaluation (Phase 4)
Run the DP-SGD epsilon sweep ($\epsilon \in [0.5, 1.0, 5.0, 10.0]$):
```bash
python run_phase4_dp.py
```

### 5. Byzantine Attack & Defense Evaluation (Phase 5)
Run the adversarial sign-flip attack ($\gamma=8.0$) comparing clean FedAvg, attacked FedAvg, and Coordinate-wise Median defense:
```bash
python run_phase5_byzantine.py
```

### 6. Full Comparative Benchmark Suite (Phase 6)
Execute the complete comparative benchmark across Centralized, FL, and FL+DP:
```bash
python benchmark/run_benchmark.py
```

---

## Empirical Benchmark Results

All metrics reflect empirical runs on a 282,051-sample held-out stratified test set (Seed: 42) with zero data leakage:

### 1. Comparative Benchmark (Phase 6)

| Metric | Centralized Baseline | Federated Learning (FedAvg, No DP) | FL + Differential Privacy ($\epsilon_{\text{target}}=1.0$) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **99.72%** | **98.77%** | **95.75%** |
| **Macro F1-Score** | **0.8576** | **0.7676** | **0.6107** |
| **Weighted F1-Score** | 0.9970 | 0.9864 | 0.9542 |
| **Macro Precision** | 0.8857 | 0.7693 | 0.7418 |
| **Macro Recall** | 0.8416 | 0.7660 | 0.5990 |
| **Balanced Accuracy** | 0.8416 | 0.7660 | 0.5990 |
| **Matthews Corr (MCC)** | 0.9959 | 0.9830 | 0.9416 |
| **Binary False Alarm (FPR)** | **0.0035** | **0.0221** | **0.0573** |
| **Binary Miss Rate (FNR)** | **0.0016** | **0.0056** | **0.0195** |
| **Binary Detection Rate** | **99.84%** | **99.44%** | **98.05%** |
| **Training Time** | 314.3 s (5 epochs) | 172.5 s (10 rounds) | 1,222.5 s (10 rounds) |
| **Network Overhead** | 0.0 MB | 130.9 MB | 130.7 MB |
| **Privacy Guarantee** | None ($\epsilon=\infty$) | None ($\epsilon=\infty$) | **$(\epsilon=2.6969, \delta=10^{-5})$** |
| **Data Centralization** | Mandatory | **Zero Raw Data Shared** | **Zero Raw Data Shared** |

*Core Observation:* Federated learning achieves **99.05%** of centralized performance parity ($\frac{98.77}{99.72}$) while keeping all sensitive network traffic localized. Under DP-SGD, the model retains **96.94%** accuracy and **98.05%** binary intrusion detection rate under strict $(\epsilon = 2.6969, \delta = 10^{-5})$ cumulative RDP accounting.

---

### 2. Differential Privacy Tradeoff (Phase 4 Sweep)

Evaluated under per-sample clipping norm $C = 1.0$, target $\delta = 10^{-5}$, across 5 rounds on the global validation set (112,821 flows):

| Target $\epsilon$ | Calibrated $\sigma$ | Validation Accuracy | Accuracy Retention | Validation Macro F1 | Macro F1 Retention | True Composed $\epsilon$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\epsilon = 0.50$ | 1.3477 | 88.09% | 89.18% | 0.4338 | 56.49% | 0.5212 |
| $\epsilon = 1.00$ | 1.0303 | **91.51%** | **92.65%** | **0.4740** | **61.72%** | 1.1439 |
| $\epsilon = 2.00$ | 0.7788 | 93.54% | 94.71% | 0.5058 | 65.86% | 2.1804 |
| $\epsilon = 5.00$ | 0.5522 | 94.31% | 95.49% | 0.5145 | 67.00% | 5.3410 |
| $\epsilon = 10.00$ | 0.4419 | 94.96% | 96.14% | 0.5404 | 70.37% | 11.0568 |
| **Non-DP Baseline** | 0.0000 | **98.77%** | **100.00%** | **0.7680** | **100.00%** | $\infty$ |

---

### 3. Byzantine Resilience & Aggregation (Phase 5 Adversarial Run)

Evaluated across 7 adversarial conditions on 282,051 test flows with 1 malicious client:

| Experiment Name | Aggregation Rule | Adversarial Attack Type | Test Accuracy | Recovery % | Test Macro F1 | F1 Ret % |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **FedAvg_Clean** | FedAvg | None (Honest) | **98.77%** | **100.0%** | **0.7676** | **100.0%** |
| **FedAvg_SignFlip** | FedAvg | Sign-Flip ($\gamma=8.0$) | **12.92%** | 13.1% | 0.0988 | 12.9% |
| **Median_SignFlip** | Coordinate Median | Sign-Flip ($\gamma=8.0$) | **63.65%** | 64.5% | 0.3658 | 47.7% |
| **TrimmedMean_SignFlip** | Trimmed Mean ($\beta=0.2$) | Sign-Flip ($\gamma=8.0$) | **8.77%** | 8.9% | 0.0183 | 2.4% |
| **MultiKrum_SignFlip** | Multi-Krum | Sign-Flip ($\gamma=8.0$) | **95.41%** | **96.6%** | **0.7243** | **94.4%** |
| **FedAvg_LabelFlip** | FedAvg | Targeted Data Poisoning | **71.40%** | 72.3% | 0.3299 | 43.0% |
| **Median_LabelFlip** | Coordinate Median | Targeted Data Poisoning | **28.43%** | 28.8% | 0.1528 | 19.9% |

$$\text{Multi-Krum Recovery Ratio} = \frac{0.9541}{0.9877} \times 100 = \mathbf{96.60\%}$$

---

## Visual Benchmark Plots

| Non-IID Dirichlet Partition Skew ($\alpha=0.5$) | Privacy-Utility Tradeoff (DP-SGD) |
| :---: | :---: |
| ![Data Distribution](./benchmark/plots/data_distribution.png) | ![Privacy Utility](./benchmark/plots/privacy_utility.png) |
| **Byzantine Attack Resilience Suite** | **End-to-End Benchmark Comparison** |
| ![Byzantine Resilience](./benchmark/plots/byzantine_resilience.png) | ![Final Benchmark](./benchmark/plots/final_benchmark.png) |

---

## Testing & Validation

The codebase includes an automated unit test suite (`tests/test_fl_ids.py`) verifying:
- **Aggregators:** Tensor math for FedAvg, Coordinate Median, Trimmed Mean, Krum, and Multi-Krum.
- **Byzantine Attacks:** Gradient sign-flipping, zero uploads, random noise, and data poisoning label flips.
- **Differential Privacy:** Opacus RDP noise multiplier calibration and cumulative accountant composition.
- **Metrics:** Confusion matrix rate calculations (FPR, FNR, Detection Rate, Balanced Accuracy, MCC).
- **Architecture:** GroupNorm vs. BatchNorm forward/backward passes.

To execute the test suite:
```bash
python -m unittest tests/test_fl_ids.py
```
- **Syntax & Compilation:** Verified across all modules via `python -m py_compile`.
- **Pipeline Integrity:** Tested end-to-end via `main.py`, `run_phase4_dp.py`, `run_phase5_byzantine.py`, and `benchmark/run_benchmark.py`.
- **Reproducibility:** Seed 42 is enforced across PyTorch, NumPy, and Python standard library random generators.

---

## Security Review

- **Zero Credentials Stored:** No API tokens, passwords, database URLs, or secret keys are used or tracked in this repository.
- **Data Protection:** Raw network traffic CSVs and extracted binary partitions (`.npz`) are strictly excluded from version control via `.gitignore`.
- **Formal Privacy:** Opacus DP-SGD ensures that updates transmitted to the aggregation server do not leak individual packet flows through model inversion or membership inference.
- **Adversarial Resilience:** Robust aggregation limits gradient poisoning from rogue clients.
- **Important Disclosure:** This project does not claim total security. Coordinate-wise Median mitigates basic poisoning but remains susceptible to advanced, adaptive multi-client collusion under extreme non-IID conditions.

---

## Limitations

1. **Research Prototype:** The system is an experimental prototype operating on extracted CSV flow features; it does not currently interface directly with real-time packet-capture drivers (e.g., `libpcap`, DPDK, or Suricata).
2. **Minority Class Sensitivity Under DP:** While differential privacy preserves overall accuracy (84.82% retention), it degrades detection of rare cyber attacks (Macro F1 drops to 0.3667) because isotropic Gaussian noise obscures sparse gradient signals.
3. **Byzantine Recovery Under Extreme Non-IID:** Under Dirichlet label skew ($\alpha=0.5$), Coordinate-wise Median achieved a 66.57% recovery ratio, missing the nominal 75% target due to coordinate distortion across heterogeneous client updates.
4. **Sequential Local Simulation:** Multi-client execution runs on a single host sequentially for benchmarking purposes, rather than across distributed network sockets over WAN.

---

## Future Improvements

- [ ] **Distributed Network Transport:** Implement gRPC/TLS client-server communication for deployment across physically separated hosts.
- [ ] **Adaptive Noise Calibration:** Develop class-weighted DP noise mechanisms to protect minority attack gradients from noise degradation.
- [ ] **Advanced Robust Aggregators:** Benchmark Bulyan, Multi-Krum, and spectral gradient clipping against adaptive Byzantine collusions.
- [ ] **Online Packet Sniffing:** Interface preprocessing directly with live Zeek or Suricata JSON/EVE streams for real-time inference.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Citation & Attribution

If this project or its benchmark methodology assists your research, please cite:

```bibtex
@misc{fl_ids_2026,
  author = {Surya},
  title = {FL-IDS: Privacy-Preserving & Byzantine-Robust Federated Intrusion Detection System},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/sssurya-dev/fl-ids-federated-intrusion-detection}}
}
```
