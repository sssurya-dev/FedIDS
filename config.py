"""
config.py — Central configuration for FL-IDS.
All hyperparameters, paths, and flags live here.

RESEARCH INTEGRITY POLICY:
  - Synthetic fallback is permanently disabled.
  - Every experiment MUST run on verified CIC-IDS2017 data.
  - Three-way split (train / val / test) is enforced.
  - Checkpoint selection uses validation Macro F1, never the test set.
  - The test set is evaluated exactly ONCE per final experiment.
  - Client-local validation + federated scaler stats avoid centralizing
    raw traffic samples on the aggregation server.
"""
from pathlib import Path
from typing import List

ROOT: Path = Path(__file__).parent.resolve()

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
DATA_RAW_DIR:          Path = ROOT / "data" / "raw"
DATA_PARTITIONS_DIR:   Path = ROOT / "data" / "partitions"
BENCHMARK_LOGS_DIR:    Path = ROOT / "benchmark" / "logs"
BENCHMARK_PLOTS_DIR:   Path = ROOT / "benchmark" / "plots"
BENCHMARK_RESULTS_DIR: Path = ROOT / "benchmark" / "results"
CHECKPOINTS_DIR:       Path = ROOT / "models" / "checkpoints"

for _d in [
    DATA_RAW_DIR, DATA_PARTITIONS_DIR,
    BENCHMARK_LOGS_DIR, BENCHMARK_PLOTS_DIR, BENCHMARK_RESULTS_DIR,
    CHECKPOINTS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset & Splitting
# ---------------------------------------------------------------------------
RAW_CSV_FILENAME: str  = "network_traffic.csv"
RAW_CSV_PATH:     Path = DATA_RAW_DIR / RAW_CSV_FILENAME
LABEL_COLUMN:     str  = "label"

# Canonical 9 consolidated attack families (sorted LabelEncoder order)
CLASS_NAMES: List[str] = [
    "BENIGN", "Bot", "Brute Force", "DDoS", "DoS",
    "Heartbleed", "Infiltration", "PortScan", "Web Attack",
]

# Three-way split proportions (72% train | 8% val | 20% test)
TRAIN_SIZE: float = 0.72
VAL_SIZE:   float = 0.08
TEST_SIZE:  float = 0.20

RANDOM_SEED: int       = 42
SEEDS:       List[int] = [42, 7, 123]

# Validation privacy mode:
#   "federated_local" -> clients evaluate locally on client_{cid}_val.npz and
#                        send aggregated counts/metrics (zero raw val data shared)
#   "central_proxy"   -> simulation-only global val_global.npz
VAL_MODE: str = "federated_local"

# ---------------------------------------------------------------------------
# Federated Learning & Non-IID Sweeps
# ---------------------------------------------------------------------------
NUM_CLIENTS:      int   = 5
CLIENT_FRACTION:  float = 0.8
NUM_ROUNDS:       int   = 20
LOCAL_EPOCHS:     int   = 2
LOCAL_BATCH_SIZE: int   = 1024
LEARNING_RATE:    float = 1e-3
WEIGHT_DECAY:     float = 1e-4

DIRICHLET_ALPHA:       float       = 0.5
DIRICHLET_ALPHA_SWEEP: List[float] = [0.1, 0.3, 0.5, 1.0, 10.0]

# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------
HIDDEN_LAYERS:        List[int] = [256, 128, 64]
DROPOUT_RATE:         float     = 0.3
USE_GROUPNORM_FOR_DP: bool      = True

# ---------------------------------------------------------------------------
# Differential Privacy (Record-Level)
# ---------------------------------------------------------------------------
USE_DP:              bool        = False
DP_MAX_GRAD_NORM:    float       = 1.0
DP_NOISE_MULTIPLIER: float       = 1.1
DP_DELTA:            float       = 1e-5
DP_EPSILON_TARGET:   float       = 1.0
DP_EPSILON_SWEEP:    List[float] = [0.5, 1.0, 2.0, 5.0, 10.0]

# ---------------------------------------------------------------------------
# Byzantine Attacks & Aggregation
# ---------------------------------------------------------------------------
NUM_BYZANTINE: int = 1
ATTACK_TYPE:   str = "sign_flip"   # sign_flip | zero | random | label_flip
AGGREGATION:   str = "fedavg"      # fedavg | median | trimmed_mean | krum | multi_krum

# ---------------------------------------------------------------------------
# Centralized Baseline
# ---------------------------------------------------------------------------
CENTRALIZED_EPOCHS:     int   = 5
CENTRALIZED_BATCH_SIZE: int   = 1024
CENTRALIZED_LR:         float = 1e-3

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_EVERY_N_ROUNDS: int  = 1
FL_LOG_PATH:        Path = BENCHMARK_LOGS_DIR / "fl_training.csv"
