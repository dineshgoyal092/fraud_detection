"""
Fraud Detection ML System - End-to-End Pipeline
================================================

Runs all 6 stages in order:

  Stage 1: Generate synthetic transaction data (100K transactions)
  Stage 2: Validate data quality
  Stage 3: Feature engineering + time-based train/val/test split
  Stage 4: Train XGBoost model
  Stage 5: Evaluate on test set + tune decision threshold
  Stage 6: Simulate production serving + drift monitoring

Usage:
    pip install -r requirements.txt
    python main.py
"""

import sys
import io
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import config
from src.data_generator      import generate_transactions, save_raw_data, load_raw_data
from src.data_validator      import validate
from src.feature_engineering import FraudFeaturePipeline, get_feature_matrix, time_based_split
from src.trainer             import FraudModelTrainer
from src.evaluator           import evaluate, tune_threshold, evaluate_by_amount, save_threshold
from src.predictor           import FraudPredictor
from src.monitor             import capture_baseline, DriftMonitor

PIPELINE_PATH  = config.MODEL_DIR / "feature_pipeline.joblib"


def banner(title: str):
    print(f"\n{'='*64}")
    print(f"  {title}")
    print(f"{'='*64}")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Generate Data
# ─────────────────────────────────────────────────────────────────────────────

def stage1_generate_data() -> pd.DataFrame:
    banner("STAGE 1: Generate Synthetic Transaction Data")

    if config.RAW_DATA_PATH.exists():
        print(f"  Data already exists at {config.RAW_DATA_PATH}, loading...")
        return load_raw_data(config.RAW_DATA_PATH)

    df = generate_transactions(
        n_transactions = config.N_TRANSACTIONS,
        fraud_rate     = config.FRAUD_RATE,
        n_pca_features = config.N_PCA_FEATURES,
        random_seed    = config.RANDOM_SEED,
    )
    save_raw_data(df, config.RAW_DATA_PATH)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Validate Data
# ─────────────────────────────────────────────────────────────────────────────

def stage2_validate(df: pd.DataFrame) -> None:
    banner("STAGE 2: Data Validation")
    report = validate(df)
    report.print_report()
    if not report.passed:
        raise ValueError("Data validation failed. Fix issues before proceeding.")
    print("  Validation passed.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

def stage3_features(df: pd.DataFrame):
    banner("STAGE 3: Feature Engineering + Train/Val/Test Split")

    # Time-based split (BEFORE feature engineering to prevent leakage)
    train_df, val_df, test_df = time_based_split(
        df, test_frac=config.TEST_FRAC, val_frac=config.VAL_FRAC
    )

    print(f"\n  Fraud counts:")
    print(f"    Train : {train_df['is_fraud'].sum():,} fraud  "
          f"({train_df['is_fraud'].mean()*100:.3f}%)")
    print(f"    Val   : {val_df['is_fraud'].sum():,} fraud  "
          f"({val_df['is_fraud'].mean()*100:.3f}%)")
    print(f"    Test  : {test_df['is_fraud'].sum():,} fraud  "
          f"({test_df['is_fraud'].mean()*100:.3f}%)")

    return train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Train Model
# ─────────────────────────────────────────────────────────────────────────────

def stage4_train(train_df: pd.DataFrame, val_df: pd.DataFrame) -> FraudModelTrainer:
    banner("STAGE 4: Model Training (XGBoost)")

    trainer = FraudModelTrainer()
    metadata = trainer.train(train_df, val_df)

    trainer.save(
        model_path    = config.MODEL_PATH,
        pipeline_path = PIPELINE_PATH,
        metadata_path = config.METADATA_PATH,
    )
    return trainer


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5 — Evaluate + Tune Threshold
# ─────────────────────────────────────────────────────────────────────────────

def stage5_evaluate(trainer: FraudModelTrainer, val_df: pd.DataFrame,
                    test_df: pd.DataFrame) -> float:
    banner("STAGE 5: Evaluation + Threshold Tuning")

    # Validation set evaluation (for threshold tuning)
    print("\n  Scoring validation set...")
    val_proba  = trainer.predict_proba(val_df)
    y_val      = val_df["is_fraud"].values

    # Tune threshold on validation set
    best_threshold = tune_threshold(y_val, val_proba)

    val_metrics = evaluate(y_val, val_proba, threshold=best_threshold,
                           label="Validation Set")

    # Test set evaluation (final held-out estimate)
    print("\n  Scoring test set (final held-out evaluation)...")
    test_proba  = trainer.predict_proba(test_df)
    y_test      = test_df["is_fraud"].values

    test_metrics = evaluate(y_test, test_proba, threshold=best_threshold,
                            label="Test Set (final)")

    # Breakdown by amount bucket
    evaluate_by_amount(test_df, test_proba, threshold=best_threshold)

    # Save threshold
    save_threshold(best_threshold, test_metrics, config.THRESHOLD_PATH)

    return best_threshold, test_proba, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Stage 6 — Production Serving + Monitoring
# ─────────────────────────────────────────────────────────────────────────────

def stage6_serve_and_monitor(trainer: FraudModelTrainer,
                              train_df: pd.DataFrame,
                              test_df: pd.DataFrame,
                              test_proba: np.ndarray) -> None:
    banner("STAGE 6: Production Serving + Drift Monitoring")

    # ── 6a. Load predictor ────────────────────────────────────────────────
    print("\n  Loading production predictor...")
    predictor = FraudPredictor()
    predictor.load(config.MODEL_PATH, PIPELINE_PATH, config.THRESHOLD_PATH)

    # ── 6b. Single transaction prediction demo ────────────────────────────
    print("\n  --- Single Transaction Prediction (real-time API demo) ---")
    sample_txns = test_df.head(5).to_dict(orient="records")
    for txn in sample_txns:
        result = predictor.predict_single(txn)
        true_label = "FRAUD" if txn["is_fraud"] == 1 else "legit"
        print(f"  {result}  | true={true_label}")

    # ── 6c. Batch prediction demo ─────────────────────────────────────────
    print("\n  --- Batch Prediction Demo (first 1000 test transactions) ---")
    batch_df  = test_df.head(1000)
    t0        = time.time()
    results   = predictor.predict_batch(batch_df)
    elapsed   = (time.time() - t0) * 1000

    n_block   = sum(1 for r in results if r.decision == "BLOCK")
    n_review  = sum(1 for r in results if r.decision == "REVIEW")
    n_approve = sum(1 for r in results if r.decision == "APPROVE")

    print(f"  Scored {len(results):,} transactions in {elapsed:.1f}ms "
          f"({elapsed/len(results):.2f}ms/txn)")
    print(f"  BLOCK:   {n_block:>5,}  ({n_block/len(results)*100:.1f}%)")
    print(f"  REVIEW:  {n_review:>5,}  ({n_review/len(results)*100:.1f}%)")
    print(f"  APPROVE: {n_approve:>5,}  ({n_approve/len(results)*100:.1f}%)")

    # ── 6d. Sample predictions with true labels ───────────────────────────
    predictor.demo_predictions(test_df, n=10)

    # ── 6e. Capture baseline ──────────────────────────────────────────────
    print("\n  --- Capturing Monitoring Baseline ---")
    train_feat  = trainer.pipeline.transform(train_df)
    train_proba = trainer.predict_proba(train_df)
    capture_baseline(
        train_feat, train_proba,
        feature_names = trainer.pipeline.feature_names(),
        path          = config.MONITOR_BASELINE,
    )

    # ── 6f. Simulate drift check on test data ────────────────────────────
    print("\n  --- Drift Check: Test Set vs Train Baseline ---")
    monitor = DriftMonitor()
    monitor.load_baseline(config.MONITOR_BASELINE)

    test_feat = trainer.pipeline.transform(test_df)
    y_test    = test_df["is_fraud"].values

    drift_report = monitor.check(
        df            = test_feat,
        y_proba       = test_proba,
        feature_names = trainer.pipeline.feature_names(),
        y_true        = y_test,
    )

    if drift_report["alerts"]:
        print(f"\n  {len(drift_report['alerts'])} alert(s) triggered.")
    else:
        print(f"\n  No drift detected. Model is stable.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print()
    print("=" * 64)
    print("  Fraud Detection ML System")
    print("  Production-grade pipeline: Data -> Train -> Serve -> Monitor")
    print("=" * 64)

    t_start = time.time()

    # Stage 1: Data
    df = stage1_generate_data()

    # Stage 2: Validate
    stage2_validate(df)

    # Stage 3: Features + split
    train_df, val_df, test_df = stage3_features(df)

    # Stage 4: Train
    trainer = stage4_train(train_df, val_df)

    # Stage 5: Evaluate
    threshold, test_proba, y_test = stage5_evaluate(trainer, val_df, test_df)

    # Stage 6: Serve + Monitor
    stage6_serve_and_monitor(trainer, train_df, test_df, test_proba)

    elapsed = time.time() - t_start
    print(f"\n{'='*64}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  Model saved  : {config.MODEL_PATH}")
    print(f"  Threshold    : {threshold:.3f}")
    print(f"{'='*64}")


if __name__ == "__main__":
    main()
