"""
Synthetic Transaction Data Generator
=====================================
Generates realistic credit card transaction data that mirrors the structure
of the Kaggle Credit Card Fraud Detection dataset:
  - V1-V28: PCA-transformed features (numerical, no raw card details)
  - Amount:  transaction amount in USD
  - Time:    seconds since first transaction in the dataset
  - is_fraud: binary label (0 = legitimate, 1 = fraud)

Fraud transactions have statistically different feature distributions
to make the classification task realistic and non-trivial.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_transactions(
    n_transactions: int = 100_000,
    fraud_rate: float = 0.0017,
    n_pca_features: int = 28,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic transaction data with realistic fraud patterns.

    Fraud patterns modelled:
    - Fraud occurs more at night (off-hours)
    - Fraud amounts cluster at mid-range ($50-$500) — avoid very low/high
    - Fraud transactions have shifted PCA feature distributions
    - Fraud is more common for certain merchant categories
    - Multiple frauds can occur on the same user (card compromise)

    Returns:
        pd.DataFrame with columns:
            transaction_id, timestamp, user_id, merchant_category,
            amount, hour_of_day, day_of_week, V1-V28, is_fraud
    """
    rng = np.random.RandomState(random_seed)

    n_fraud  = max(1, int(n_transactions * fraud_rate))
    n_legit  = n_transactions - n_fraud

    print(f"  Generating {n_transactions:,} transactions "
          f"({n_fraud:,} fraud = {fraud_rate*100:.2f}%)")

    # ── Time feature (seconds since start, sorted → temporal ordering) ──────
    # Legit transactions: spread across 48 hours (172800 seconds)
    legit_time = np.sort(rng.uniform(0, 172800, n_legit))
    # Fraud: concentrated in night hours (0-6h and 22-24h)
    night_sec = list(range(0, 21600)) + list(range(79200, 172800))
    fraud_time = np.sort(rng.choice(night_sec, n_fraud, replace=True).astype(float)
                         + rng.uniform(0, 1, n_fraud))

    # ── User IDs ─────────────────────────────────────────────────────────────
    n_users       = int(n_transactions * 0.4)   # fewer users than transactions
    legit_users   = rng.randint(0, n_users, n_legit)
    # Fraud: a small pool of compromised cards
    n_compromised = max(10, int(n_users * 0.02))
    fraud_users   = rng.randint(0, n_compromised, n_fraud)

    # ── Merchant categories ───────────────────────────────────────────────────
    categories    = ['retail', 'food', 'travel', 'online', 'atm', 'gas', 'luxury']
    # Fraud skews toward online/atm
    legit_cat_p   = [0.30, 0.25, 0.15, 0.15, 0.05, 0.08, 0.02]
    fraud_cat_p   = [0.05, 0.05, 0.10, 0.40, 0.25, 0.05, 0.10]
    legit_cats    = rng.choice(categories, n_legit,  p=legit_cat_p)
    fraud_cats    = rng.choice(categories, n_fraud,  p=fraud_cat_p)

    # ── Amount ────────────────────────────────────────────────────────────────
    # Legit: log-normal distribution ($1 - $5000)
    legit_amount  = np.clip(np.exp(rng.normal(3.5, 1.5, n_legit)), 0.5, 5000)
    # Fraud: bimodal — small test transactions + mid-range cashout
    fraud_small   = rng.uniform(0.5, 5.0, n_fraud // 2)
    fraud_mid     = rng.uniform(50, 500, n_fraud - n_fraud // 2)
    fraud_amount  = np.concatenate([fraud_small, fraud_mid])
    rng.shuffle(fraud_amount)

    # ── PCA features V1-V28 ───────────────────────────────────────────────────
    # Legit: multivariate normal centered near 0
    legit_cov  = np.eye(n_pca_features) * 1.0
    # Add some correlations between adjacent features
    for i in range(n_pca_features - 1):
        legit_cov[i, i+1] = legit_cov[i+1, i] = 0.3

    legit_V    = rng.multivariate_normal(
        mean=np.zeros(n_pca_features), cov=legit_cov, size=n_legit
    )

    # Fraud: different means and higher variance for several features
    fraud_mean = np.zeros(n_pca_features)
    fraud_mean[[0, 1, 2, 3, 4]]    = [-3.0, 2.5, -2.0, 1.8, -1.5]   # V1-V5 most discriminative
    fraud_mean[[9, 10, 11, 13, 16]] = [2.0, -1.5, 1.2, -2.0, 1.0]    # other informative features
    fraud_cov  = legit_cov * 1.5

    fraud_V    = rng.multivariate_normal(
        mean=fraud_mean, cov=fraud_cov, size=n_fraud
    )

    # ── Assemble DataFrames ───────────────────────────────────────────────────
    def make_df(time_arr, users, cats, amounts, V_arr, label):
        df = pd.DataFrame(V_arr, columns=[f"V{i+1}" for i in range(n_pca_features)])
        df.insert(0, "time",               time_arr)
        df.insert(1, "user_id",            users)
        df.insert(2, "merchant_category",  cats)
        df.insert(3, "amount",             np.round(amounts, 2))
        df["is_fraud"] = label
        return df

    legit_df = make_df(legit_time, legit_users, legit_cats, legit_amount, legit_V, 0)
    fraud_df = make_df(fraud_time, fraud_users, fraud_cats, fraud_amount, fraud_V, 1)

    df = pd.concat([legit_df, fraud_df], ignore_index=True)

    # Sort by time (critical: preserves temporal order for time-based splits)
    df = df.sort_values("time").reset_index(drop=True)

    # Add transaction_id and timestamp
    df.insert(0, "transaction_id", [f"TXN{i:08d}" for i in range(len(df))])
    base_time  = pd.Timestamp("2024-01-01")
    df.insert(1, "timestamp", base_time + pd.to_timedelta(df["time"], unit="s"))
    df["hour_of_day"]  = df["timestamp"].dt.hour
    df["day_of_week"]  = df["timestamp"].dt.dayofweek
    df = df.drop(columns=["time"])

    return df


def save_raw_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved {len(df):,} rows to {path}")
    print(f"  Fraud rate: {df['is_fraud'].mean()*100:.3f}%  "
          f"({df['is_fraud'].sum():,} fraud / {len(df):,} total)")


def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    print(f"  Loaded {len(df):,} transactions from {path}")
    return df
