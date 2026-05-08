"""
Model Evaluator
===============
Comprehensive evaluation of a trained fraud detection model.

Metrics reported:
  - AUC-ROC      : overall discrimination ability
  - AUC-PR       : precision-recall tradeoff (primary metric for imbalanced data)
  - F1, Precision, Recall at optimal threshold
  - Confusion matrix (TP, FP, TN, FN)
  - Business cost analysis (FN cost >> FP cost for fraud)
  - Threshold sweep to find optimal operating point
  - Performance by amount bucket (do we miss high-value fraud?)

Threshold tuning logic:
  - Sweep thresholds 0.01 -> 0.99
  - For each threshold compute: cost = FN * FN_COST + FP * FP_COST
  - Pick threshold that minimizes total business cost
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

import config


def evaluate(y_true: np.ndarray, y_proba: np.ndarray,
             threshold: float = 0.5, label: str = "Evaluation") -> dict:
    """
    Full evaluation suite for a binary classifier.

    Args:
        y_true   : true labels (0/1)
        y_proba  : model predicted probabilities for class 1 (fraud)
        threshold: decision threshold
        label    : display label for print output

    Returns:
        dict of all metrics
    """
    y_pred = (y_proba >= threshold).astype(int)

    auc_roc = roc_auc_score(y_true, y_proba)
    auc_pr  = average_precision_score(y_true, y_proba)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    prec    = precision_score(y_true, y_pred, zero_division=0)
    rec     = recall_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    # Business cost
    cost = fn * config.FN_COST + fp * config.FP_COST

    print(f"\n  === {label} ===")
    print(f"  Threshold    : {threshold:.3f}")
    print(f"  AUC-ROC      : {auc_roc:.4f}")
    print(f"  AUC-PR       : {auc_pr:.4f}   <- primary metric")
    print(f"  F1 Score     : {f1:.4f}")
    print(f"  Precision    : {prec:.4f}  (of flagged, how many are fraud)")
    print(f"  Recall       : {rec:.4f}  (of all fraud, how many caught)")
    print(f"\n  Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                    Legit    Fraud")
    print(f"  Actual  Legit  [{tn:>8,}  {fp:>8,} ]  <- FP = false alarms")
    print(f"          Fraud  [{fn:>8,}  {tp:>8,} ]  <- FN = missed fraud")
    print(f"\n  Business Impact (FN_cost={config.FN_COST}x FP_cost={config.FP_COST}x):")
    print(f"    Missed fraud (FN): {fn:,}  x {config.FN_COST} = {fn*config.FN_COST:,.0f}")
    print(f"    False alarms (FP): {fp:,}  x {config.FP_COST} = {fp*config.FP_COST:,.0f}")
    print(f"    Total cost score : {cost:,.0f}")

    return {
        "threshold":  threshold,
        "auc_roc":    round(float(auc_roc), 4),
        "auc_pr":     round(float(auc_pr), 4),
        "f1":         round(float(f1), 4),
        "precision":  round(float(prec), 4),
        "recall":     round(float(rec), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "business_cost": float(cost),
    }


def tune_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Sweep thresholds and find the one that minimises total business cost.
    Business cost = FN * FN_COST + FP * FP_COST

    Returns: optimal threshold (float)
    """
    thresholds = np.arange(0.01, 0.99, 0.01)
    best_thresh = 0.5
    best_cost   = float("inf")
    results     = []

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        cm     = confusion_matrix(y_true, y_pred)
        if cm.shape != (2, 2):
            continue
        tn, fp, fn, tp = cm.ravel()
        cost = fn * config.FN_COST + fp * config.FP_COST
        results.append((t, cost, fn, fp, tp))
        if cost < best_cost:
            best_cost   = cost
            best_thresh = t

    print(f"\n  Threshold tuning (FN_cost={config.FN_COST}, FP_cost={config.FP_COST}):")
    print(f"    Optimal threshold : {best_thresh:.2f}")
    print(f"    Optimal cost      : {best_cost:,.0f}")

    # Show cost landscape around optimum
    print(f"\n    Threshold sweep (sample):")
    print(f"    {'Threshold':>10} {'Cost':>10} {'FN':>8} {'FP':>8} {'TP':>8}")
    step = max(1, len(results) // 10)
    for t, cost, fn, fp, tp in results[::step]:
        marker = " <-- optimal" if abs(t - best_thresh) < 0.015 else ""
        print(f"    {t:>10.2f} {cost:>10.0f} {fn:>8} {fp:>8} {tp:>8}{marker}")

    return best_thresh


def evaluate_by_amount(df: pd.DataFrame, y_proba: np.ndarray,
                       threshold: float = 0.5) -> None:
    """
    Evaluate recall broken down by transaction amount bucket.
    High-value fraud missed = big financial loss.
    """
    df = df.copy()
    df["y_proba"] = y_proba
    df["y_pred"]  = (y_proba >= threshold).astype(int)

    bins   = [0, 10, 50, 200, 500, 2000, float("inf")]
    labels = ["<$10", "$10-50", "$50-200", "$200-500", "$500-2k", ">$2k"]
    df["amount_bucket"] = pd.cut(df["amount"], bins=bins, labels=labels)

    fraud_df = df[df["is_fraud"] == 1]
    print(f"\n  Recall by Amount Bucket (critical for high-value fraud):")
    print(f"  {'Bucket':<12} {'Fraud':>8} {'Caught':>8} {'Recall':>8} {'Avg Amt':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    for label in labels:
        bucket = fraud_df[fraud_df["amount_bucket"] == label]
        if len(bucket) == 0:
            continue
        caught = bucket["y_pred"].sum()
        recall = caught / len(bucket)
        avg_amt = bucket["amount"].mean()
        flag    = " !" if recall < 0.50 else ""
        print(f"  {label:<12} {len(bucket):>8} {caught:>8} {recall:>8.1%} {avg_amt:>10.2f}{flag}")


def save_threshold(threshold: float, metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"threshold": threshold, "metrics": metrics}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n  Saved threshold {threshold:.3f} -> {path}")


def load_threshold(path: Path) -> float:
    with open(path) as f:
        return json.load(f)["threshold"]
