"""
Production Predictor
=====================
The inference interface used in production serving.

Supports:
  - Single transaction prediction (real-time API)
  - Batch prediction (batch scoring pipeline)
  - Three-tier decision output: BLOCK / REVIEW / APPROVE

Decision tiers:
  - score >= HIGH_RISK_THRESHOLD  → BLOCK   (auto-decline)
  - score >= threshold            → REVIEW  (send to analyst queue)
  - score <  LOW_RISK_THRESHOLD   → APPROVE (auto-approve)
  - else                          → REVIEW

This separation is critical in production:
  - Not every flagged transaction should be auto-blocked (high FP rate)
  - High confidence frauds can be auto-blocked for speed
  - Medium confidence go to human review queue
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional

import config
from src.feature_engineering import FraudFeaturePipeline, get_feature_matrix
from src.data_validator import validate


@dataclass
class PredictionResult:
    transaction_id: str
    fraud_score:    float        # 0.0 - 1.0
    decision:       str          # BLOCK / REVIEW / APPROVE
    risk_tier:      str          # HIGH / MEDIUM / LOW
    confidence:     str          # model confidence label

    def __str__(self):
        return (f"TXN={self.transaction_id:<14} | "
                f"score={self.fraud_score:.4f} | "
                f"decision={self.decision:<7} | "
                f"risk={self.risk_tier}")


class FraudPredictor:
    """
    Production-ready predictor. Load once, call many times.

    Usage:
        predictor = FraudPredictor()
        predictor.load(model_path, pipeline_path, threshold_path)
        result = predictor.predict_single(txn_dict)
    """

    def __init__(self):
        self.model     = None
        self.pipeline  = FraudFeaturePipeline()
        self.threshold = config.DEFAULT_THRESHOLD
        self._loaded   = False

    # ── Loading ────────────────────────────────────────────────────────────

    def load(self, model_path: Path, pipeline_path: Path,
             threshold_path: Optional[Path] = None) -> None:
        self.model = joblib.load(model_path)
        self.pipeline.load(pipeline_path)
        if threshold_path and threshold_path.exists():
            with open(threshold_path) as f:
                self.threshold = json.load(f)["threshold"]
        self._loaded = True
        print(f"  Predictor loaded  |  threshold={self.threshold:.3f}")

    # ── Prediction ─────────────────────────────────────────────────────────

    def predict_single(self, txn: dict) -> PredictionResult:
        """
        Score a single transaction dict.
        Suitable for real-time API endpoint (< 10ms per call after loading).
        """
        df = pd.DataFrame([txn])
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        scores = self._score(df)
        return self._make_decision(txn.get("transaction_id", "UNKNOWN"), scores[0])

    def predict_batch(self, df: pd.DataFrame) -> List[PredictionResult]:
        """
        Score a batch of transactions.
        Suitable for nightly batch scoring or backfill.
        """
        if not self._loaded:
            raise RuntimeError("Predictor not loaded. Call load() first.")

        # Validate before scoring
        report = validate(df, is_inference=True)
        if not report.passed:
            raise ValueError(f"Batch validation failed: {report.errors}")

        scores = self._score(df)
        return [
            self._make_decision(row["transaction_id"], score)
            for (_, row), score in zip(df.iterrows(), scores)
        ]

    def score_array(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw fraud probability scores (for evaluation / monitoring)."""
        return self._score(df)

    # ── Internal ───────────────────────────────────────────────────────────

    def _score(self, df: pd.DataFrame) -> np.ndarray:
        if not self._loaded:
            raise RuntimeError("Predictor not loaded.")
        feat = self.pipeline.transform(df)
        X, _ = get_feature_matrix(feat, self.pipeline)
        return self.model.predict_proba(X)[:, 1]

    def _make_decision(self, txn_id: str, score: float) -> PredictionResult:
        if score >= config.HIGH_RISK_THRESHOLD:
            decision  = "BLOCK"
            risk_tier = "HIGH"
        elif score >= self.threshold:
            decision  = "REVIEW"
            risk_tier = "MEDIUM"
        elif score < config.LOW_RISK_THRESHOLD:
            decision  = "APPROVE"
            risk_tier = "LOW"
        else:
            decision  = "REVIEW"
            risk_tier = "MEDIUM"

        if score >= 0.9 or score <= 0.1:
            confidence = "HIGH"
        elif score >= 0.7 or score <= 0.3:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        return PredictionResult(
            transaction_id=str(txn_id),
            fraud_score=round(float(score), 4),
            decision=decision,
            risk_tier=risk_tier,
            confidence=confidence,
        )

    def demo_predictions(self, df: pd.DataFrame, n: int = 10) -> None:
        """Print sample predictions with true labels for inspection."""
        has_labels = "is_fraud" in df.columns
        sample     = df.head(n * 5)  # sample from first N*5 rows

        scores  = self._score(sample)
        results = [
            self._make_decision(row["transaction_id"], score)
            for (_, row), score in zip(sample.iterrows(), scores)
        ]

        # Show mix of fraud + legit
        if has_labels:
            fraud_idx = sample[sample["is_fraud"] == 1].index[:n // 2]
            legit_idx = sample[sample["is_fraud"] == 0].index[:n // 2]
            show_idx  = list(fraud_idx) + list(legit_idx)
        else:
            show_idx = list(sample.index[:n])

        print(f"\n  Sample Predictions (n={min(n, len(show_idx))}):")
        print(f"  {'TXN ID':<16} {'Amount':>8} {'Score':>7} {'Decision':<8} {'Risk':<8}"
              + ("  True Label" if has_labels else ""))
        print(f"  {'-'*16} {'-'*8} {'-'*7} {'-'*8} {'-'*8}"
              + ("  ----------" if has_labels else ""))

        shown = 0
        for pos, (idx, row) in enumerate(sample.iterrows()):
            if idx not in show_idx:
                continue
            r     = results[pos]
            label = ""
            if has_labels:
                true = "FRAUD" if row["is_fraud"] == 1 else "legit"
                match = "" if (r.decision == "APPROVE" and true == "legit") or \
                              (r.decision in ("BLOCK", "REVIEW") and true == "FRAUD") else " !"
                label = f"  {true:<7}{match}"
            print(f"  {r.transaction_id:<16} ${row['amount']:>7.2f} "
                  f"{r.fraud_score:>7.4f} {r.decision:<8} {r.risk_tier:<8}{label}")
            shown += 1
            if shown >= n:
                break
