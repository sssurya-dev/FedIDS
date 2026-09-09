"""
run_phase6_benchmark.py — Phase 6: Full Benchmark Suite & Visualization.

Executes the end-to-end comparative benchmark across three configurations:
  1. Centralized baseline (all client data pooled)
  2. Federated Learning (FedAvg, Dirichlet non-IID alpha=0.5, no DP)
  3. Federated Learning + Differential Privacy (FedAvg with Opacus DP-SGD, epsilon=1.0)

Outputs:
  - benchmark/results/final_comparison.csv
  - benchmark/plots/final_benchmark.png

Usage:
    python run_phase6_benchmark.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from benchmark.run_benchmark import main

if __name__ == "__main__":
    main()
