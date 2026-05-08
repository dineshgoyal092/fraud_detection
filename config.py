"""
Central configuration for the Fraud Detection ML system.
All tuneable parameters live here — no magic numbers scattered in code.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DATA_DIR      = BASE_DIR / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR     = DATA_DIR / "models"

RAW_DATA_PATH       = RAW_DIR / "transactions.csv"
PROCESSED_DATA_PATH = PROCESSED_DIR / "features.csv"
MODEL_PATH          = MODEL_DIR / "fraud_model.joblib"
METADATA_PATH       = MODEL_DIR / "model_metadata.json"
THRESHOLD_PATH      = MODEL_DIR / "threshold.json"
MONITOR_BASELINE    = MODEL_DIR / "monitor_baseline.json"

# ── Data generation ────────────────────────────────────────────────────────
N_TRANSACTIONS = 100_000     # total synthetic transactions
FRAUD_RATE     = 0.0017      # 0.17%  (mirrors real credit card data)
RANDOM_SEED    = 42
N_PCA_FEATURES = 28          # V1-V28 PCA-transformed features

# ── Split strategy: time-based (no leakage) ────────────────────────────────
# Data is sorted by time; last TEST_FRAC goes to test set
TEST_FRAC = 0.20
VAL_FRAC  = 0.10             # of the remaining training data

# ── Preprocessing ──────────────────────────────────────────────────────────
AMOUNT_LOG_TRANSFORM = True  # log1p(Amount) to reduce skew
DROP_COLUMNS = ["transaction_id", "timestamp"]  # not used as model features

# ── Model (XGBoost) ────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     500,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma":            1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "eval_metric":      "aucpr",   # AUC-PR is right metric for imbalance
    "random_state":     RANDOM_SEED,
    "n_jobs":           -1,
    "verbosity":        0,
}

EARLY_STOPPING_ROUNDS = 30

# ── Threshold tuning ───────────────────────────────────────────────────────
# Business cost: FN (missed fraud) is 10x worse than FP (false alarm)
# Adjust to reflect real business costs
FN_COST = 10.0    # cost of missing a fraud
FP_COST = 1.0     # cost of flagging a legit transaction

# ── Monitoring ─────────────────────────────────────────────────────────────
PSI_THRESHOLD      = 0.20    # Population Stability Index alert threshold
AUC_DROP_THRESHOLD = 0.05    # alert if AUC-PR drops more than 5%
FRAUD_RATE_DRIFT   = 0.005   # alert if fraud rate changes by +/- 0.5pp

# ── Serving ────────────────────────────────────────────────────────────────
DEFAULT_THRESHOLD  = 0.5     # overridden by tuned threshold at runtime
HIGH_RISK_THRESHOLD = 0.80   # above this → auto-block
LOW_RISK_THRESHOLD  = 0.10   # below this → auto-approve
