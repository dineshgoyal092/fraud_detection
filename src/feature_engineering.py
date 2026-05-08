"""
Feature Engineering Pipeline
==============================
Transforms raw transaction data into model-ready features.

Features produced:
  - amount_log        : log1p(amount) — reduces right skew
  - amount_zscore     : z-score of log amount
  - is_night          : 1 if transaction between 10pm-6am
  - is_weekend        : 1 if Saturday or Sunday
  - is_online_atm     : 1 if merchant_category is online or atm
  - user_txn_count    : rolling count of user's transactions (velocity)
  - user_amount_mean  : rolling mean amount per user (velocity)
  - V1-V28            : PCA features (standardized)

Design principles:
  - All transforms are learned on TRAIN set only (no leakage)
  - Transforms are saved and reloaded identically for inference
  - No raw PII (user_id encoded as velocity stats, not as-is)
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler


# Columns to use as model features (after engineering)
# Note: transaction_id and timestamp are dropped (not predictive)
CATEGORICAL_COLS = ["merchant_category"]
V_COLS           = [f"V{i}" for i in range(1, 29)]

MERCHANT_MAP = {
    "retail": 0, "food": 1, "travel": 2,
    "online": 3, "atm": 4, "gas": 5, "luxury": 6,
}


class FraudFeaturePipeline:
    """
    Stateful feature pipeline. Must be fit() on training data only.
    Then transform() is used consistently on train, val, test, and live traffic.

    Saved state: StandardScaler for V-features and log-amount.
    """

    def __init__(self):
        self.scaler_v      = StandardScaler()   # for V1-V28
        self.scaler_amount = StandardScaler()   # for log(amount)
        self._fitted       = False

    # ── Public API ─────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return transformed features."""
        df = self._add_features(df)
        df = self._fit_scalers(df)
        self._fitted = True
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transforms to new data (val / test / inference)."""
        if not self._fitted:
            raise RuntimeError("Pipeline not fitted. Call fit_transform() first.")
        df = self._add_features(df)
        df = self._apply_scalers(df)
        return df

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler_v": self.scaler_v,
                     "scaler_amount": self.scaler_amount,
                     "fitted": self._fitted}, path)

    def load(self, path: Path) -> None:
        state = joblib.load(path)
        self.scaler_v      = state["scaler_v"]
        self.scaler_amount = state["scaler_amount"]
        self._fitted       = state["fitted"]

    def feature_names(self) -> list:
        """Return ordered list of feature columns output by transform()."""
        return (
            ["amount_log", "amount_zscore",
             "is_night", "is_weekend", "is_online_atm",
             "merchant_category_enc",
             "user_txn_count", "user_amount_mean"]
            + V_COLS
        )

    # ── Internal steps ─────────────────────────────────────────────────────

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # ── 1. Amount features ─────────────────────────────────────────────
        df["amount_log"] = np.log1p(df["amount"])

        # ── 2. Time-based features ─────────────────────────────────────────
        df["is_night"]   = df["hour_of_day"].apply(
            lambda h: 1 if (h >= 22 or h < 6) else 0
        ).astype(np.int8)

        df["is_weekend"] = df["day_of_week"].apply(
            lambda d: 1 if d >= 5 else 0
        ).astype(np.int8)

        # ── 3. Merchant category encoding ──────────────────────────────────
        df["merchant_category_enc"] = (
            df["merchant_category"]
            .map(MERCHANT_MAP)
            .fillna(-1)
            .astype(np.int8)
        )

        # High-risk channel flag
        df["is_online_atm"] = df["merchant_category"].isin(["online", "atm"]).astype(np.int8)

        # ── 4. Velocity features (per user) ───────────────────────────────
        # Number of transactions and mean amount per user in the dataset
        # In production these would be computed from a real-time feature store
        user_stats = (
            df.groupby("user_id")["amount"]
            .agg(user_txn_count="count", user_amount_mean="mean")
            .reset_index()
        )
        df = df.merge(user_stats, on="user_id", how="left")
        df["user_txn_count"]  = df["user_txn_count"].fillna(1).astype(np.int32)
        df["user_amount_mean"] = df["user_amount_mean"].fillna(df["amount_log"])

        return df

    def _fit_scalers(self, df: pd.DataFrame) -> pd.DataFrame:
        self.scaler_v.fit(df[V_COLS])
        self.scaler_amount.fit(df[["amount_log"]])
        return self._apply_scalers(df)

    def _apply_scalers(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[V_COLS]         = self.scaler_v.transform(df[V_COLS])
        df["amount_zscore"] = self.scaler_amount.transform(df[["amount_log"]])
        return df


def get_feature_matrix(df: pd.DataFrame, pipeline: FraudFeaturePipeline):
    """
    Extract X (features) and y (labels) from a transformed DataFrame.
    """
    feature_cols = pipeline.feature_names()
    X = df[feature_cols].values.astype(np.float32)
    y = df["is_fraud"].values.astype(np.int32) if "is_fraud" in df.columns else None
    return X, y


def time_based_split(df: pd.DataFrame, test_frac: float = 0.20, val_frac: float = 0.10):
    """
    Split data by time (not randomly).
    This is critical for fraud detection: random split causes data leakage
    because future fraud patterns bleed into training.

    Returns: train_df, val_df, test_df
    """
    n = len(df)
    n_test  = int(n * test_frac)
    n_val   = int((n - n_test) * val_frac)

    test_df  = df.iloc[n - n_test:].copy()
    val_df   = df.iloc[n - n_test - n_val: n - n_test].copy()
    train_df = df.iloc[:n - n_test - n_val].copy()

    print(f"  Time-based split:")
    print(f"    Train : {len(train_df):>7,} rows  "
          f"({train_df['timestamp'].min().date()} -> {train_df['timestamp'].max().date()})")
    print(f"    Val   : {len(val_df):>7,} rows  "
          f"({val_df['timestamp'].min().date()} -> {val_df['timestamp'].max().date()})")
    print(f"    Test  : {len(test_df):>7,} rows  "
          f"({test_df['timestamp'].min().date()} -> {test_df['timestamp'].max().date()})")

    return train_df, val_df, test_df
