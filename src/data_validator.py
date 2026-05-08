"""
Data Validator
==============
Validates incoming transaction data before it enters the ML pipeline.
Catches data quality issues early — before they silently corrupt model training
or produce wrong predictions in production.

Checks:
  1. Schema validation    — expected columns and dtypes
  2. Null / missing check — no NaNs in critical fields
  3. Range validation     — amounts > 0, valid hours (0-23), etc.
  4. Class distribution   — fraud rate sanity check
  5. Duplicate check      — no duplicate transaction_ids
  6. Temporal ordering    — timestamps should be monotonically increasing
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List


# Expected schema: column -> (dtype_check_fn, description)
SCHEMA = {
    "transaction_id":   (lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s), "string ID"),
    "timestamp":        (lambda s: pd.api.types.is_datetime64_any_dtype(s), "datetime"),
    "user_id":          (lambda s: pd.api.types.is_integer_dtype(s), "integer"),
    "merchant_category":(lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s), "string category"),
    "amount":           (lambda s: pd.api.types.is_numeric_dtype(s), "numeric"),
    "hour_of_day":      (lambda s: pd.api.types.is_integer_dtype(s), "integer 0-23"),
    "day_of_week":      (lambda s: pd.api.types.is_integer_dtype(s), "integer 0-6"),
    "is_fraud":         (lambda s: s.isin([0, 1]).all(),           "binary 0/1"),
}

RANGE_CHECKS = {
    "amount":       (lambda s: (s > 0).all(),          "all amounts must be > 0"),
    "hour_of_day":  (lambda s: s.between(0, 23).all(), "hour must be 0-23"),
    "day_of_week":  (lambda s: s.between(0, 6).all(),  "day_of_week must be 0-6"),
}

# PCA feature columns
V_COLS = [f"V{i}" for i in range(1, 29)]


@dataclass
class ValidationReport:
    passed: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def fail(self, msg: str):
        self.passed = False
        self.errors.append(f"[ERROR] {msg}")

    def warn(self, msg: str):
        self.warnings.append(f"[WARN]  {msg}")

    def info(self, key: str, val):
        self.stats[key] = val

    def print_report(self):
        print("\n  --- Data Validation Report ---")
        status = "PASSED" if self.passed else "FAILED"
        print(f"  Status : {status}")
        for e in self.errors:
            print(f"  {e}")
        for w in self.warnings:
            print(f"  {w}")
        for k, v in self.stats.items():
            print(f"  [INFO]  {k}: {v}")
        print("  ------------------------------")


def validate(df: pd.DataFrame, is_inference: bool = False) -> ValidationReport:
    """
    Run all validation checks on a transaction DataFrame.

    Args:
        df:            raw transaction DataFrame
        is_inference:  if True, skip checks that require is_fraud column

    Returns:
        ValidationReport with passed/errors/warnings/stats
    """
    report = ValidationReport()
    report.info("n_rows", len(df))
    report.info("n_columns", len(df.columns))

    # 1. Schema — check required columns exist
    required = list(SCHEMA.keys()) + V_COLS
    if is_inference:
        required = [c for c in required if c != "is_fraud"]

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        report.fail(f"Missing columns: {missing_cols}")
        return report   # can't continue without columns

    # 2. Dtype checks
    for col, (check_fn, desc) in SCHEMA.items():
        if col == "is_fraud" and is_inference:
            continue
        if col in df.columns and not check_fn(df[col]):
            report.fail(f"Column '{col}' failed dtype check: expected {desc}")

    # 3. Null / missing values
    null_counts = df[required].isnull().sum()
    nulls = null_counts[null_counts > 0]
    if not nulls.empty:
        report.fail(f"Null values found:\n{nulls.to_dict()}")

    # 4. Range validation
    for col, (check_fn, desc) in RANGE_CHECKS.items():
        if col in df.columns:
            if not check_fn(df[col].dropna()):
                report.fail(f"Range check failed for '{col}': {desc}")

    # 5. V features — check no extreme values (> 50 std deviations)
    v_data = df[V_COLS].select_dtypes(include=[np.number])
    extreme = (v_data.abs() > 50).any()
    extreme_cols = extreme[extreme].index.tolist()
    if extreme_cols:
        report.warn(f"Extreme values (>50) in PCA features: {extreme_cols}")

    # 6. Duplicates
    dup_count = df["transaction_id"].duplicated().sum()
    if dup_count > 0:
        report.fail(f"{dup_count} duplicate transaction_ids found")

    # 7. Temporal ordering
    if "timestamp" in df.columns and pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        if not df["timestamp"].is_monotonic_increasing:
            report.warn("Timestamps are not sorted — will sort before training")

    # 8. Class distribution (training only)
    if not is_inference and "is_fraud" in df.columns:
        fraud_rate = df["is_fraud"].mean()
        report.info("fraud_rate", f"{fraud_rate*100:.3f}%")
        report.info("n_fraud",    int(df["is_fraud"].sum()))
        report.info("n_legit",    int((df["is_fraud"] == 0).sum()))
        if fraud_rate > 0.10:
            report.warn(f"Unusually high fraud rate: {fraud_rate*100:.1f}% (expected < 10%)")
        if fraud_rate < 0.001:
            report.warn(f"Very low fraud rate: {fraud_rate*100:.3f}% — model may struggle")
        if df["is_fraud"].sum() < 50:
            report.fail(f"Too few fraud samples: {df['is_fraud'].sum()} (need >= 50)")

    # 9. Amount distribution
    report.info("amount_median", f"${df['amount'].median():.2f}")
    report.info("amount_max",    f"${df['amount'].max():.2f}")
    report.info("amount_zeros",  int((df["amount"] <= 0).sum()))

    return report
