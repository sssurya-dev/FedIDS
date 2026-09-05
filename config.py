"""
config.py — Central configuration for FL-IDS.
All hyperparameters, paths, and flags live here.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

ROOT: Path = Path(__file__).parent.resolve()

DATA_RAW_DIR: Path = ROOT / "data" / "raw"
DATA_PARTITIONS_DIR: Path = ROOT / "data" / "partitions"
BENCHMARK_LOGS_DIR: Path = ROOT / "benchmark" / "logs"
BENCHMARK_PLOTS_DIR: Path = ROOT / "benchmark" / "plots"
BENCHMARK_RESULTS_DIR: Path = ROOT / "benchmark" / "results"

for _d in [
    DATA_RAW_DIR, DATA_PARTITIONS_DIR,
    BENCHMARK_LOGS_DIR, BENCHMARK_PLOTS_DIR, BENCHMARK_RESULTS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

RAW_CSV_FILENAME: str = "network_traffic.csv"
RAW_CSV_PATH: Path = DATA_RAW_DIR / RAW_CSV_FILENAME
LABEL_COLUMN: str = "label"
TEST_SIZE: float = 0.20
RANDOM_SEED: int = 42

NUM_CLIENTS: int = 5
CLIENT_FRACTION: float = 0.8
NUM_ROUNDS: int = 50
LOCAL_EPOCHS: int = 5
LOCAL_BATCH_SIZE: int = 256
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 1e-4

DIRICHLET_ALPHA: float = 0.5

HIDDEN_LAYERS: List[int] = field(default_factory=lambda: [256, 128, 64]) if False else [256, 128, 64]
DROPOUT_RATE: float = 0.3

USE_DP: bool = False
DP_MAX_GRAD_NORM: float = 1.0
DP_NOISE_MULTIPLIER: float = 1.1
DP_DELTA: float = 1e-5
DP_EPSILON_TARGET: float = 1.0

DP_EPSILON_SWEEP: List[float] = [0.5, 1.0, 5.0, 10.0]

NUM_BYZANTINE: int = 1
ATTACK_TYPE: str = "sign_flip"

AGGREGATION: str = "fedavg"

CENTRALIZED_EPOCHS: int = 30
CENTRALIZED_BATCH_SIZE: int = 512
CENTRALIZED_LR: float = 1e-3

LOG_EVERY_N_ROUNDS: int = 1
FL_LOG_PATH: Path = BENCHMARK_LOGS_DIR / "fl_training.csv"
