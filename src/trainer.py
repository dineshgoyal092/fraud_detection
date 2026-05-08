"""
Model Trainer
=============
Trains an XGBoost classifier for fraud detection.

Design decisions:
  - scale_pos_weight handles class imbalance without oversampling (faster + less memory)
  - Early stopping on validation AUC-PR (right metric for imbalanced classification)
  - Time-based train/val split — never random split for fraud detection
  - Model + pipeline saved together with metadata for full reproducibility
"""

import json
import time
import numpy as np
import joblib
from pathlib import Path
from typing import Tuple

import xgboost as xgb
from sklearn.utils.class_weight import compute_class_weight

import config
from src.feature_engineering import FraudFeaturePipeline, get_feature_matrix


class FraudModelTrainer:

    def __init__(self):
        self.model    = None
        self.pipeline = FraudFeaturePipeline()
        self.metadata = {}

    def train(self, train_df, val_df) -> dict:
        """
        Full training pipeline:
          1. Feature engineering (fit on train, transform train+val)
          2. Compute scale_pos_weight for class imbalance
          3. Train XGBoost with early stopping on val AUC-PR
          4. Save model + pipeline + metadata

        Returns: training metadata dict
        """
        print("\n  [1/3] Feature engineering...")
        train_feat = self.pipeline.fit_transform(train_df)
        val_feat   = self.pipeline.transform(val_df)

        X_train, y_train = get_feature_matrix(train_feat, self.pipeline)
        X_val,   y_val   = get_feature_matrix(val_feat,   self.pipeline)

        print(f"         Train: {X_train.shape}  fraud={y_train.sum():,}")
        print(f"         Val:   {X_val.shape}    fraud={y_val.sum():,}")

        # ── Class imbalance: scale_pos_weight ─────────────────────────────
        # Tells XGBoost: "each fraud sample is worth N legit samples"
        # Formula: n_negative / n_positive
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        scale_pos_weight = n_neg / max(n_pos, 1)
        print(f"\n  [2/3] Class imbalance:")
        print(f"         n_legit={n_neg:,}  n_fraud={n_pos:,}")
        print(f"         scale_pos_weight = {scale_pos_weight:.1f}")

        # ── Train XGBoost ─────────────────────────────────────────────────
        print(f"\n  [3/3] Training XGBoost...")
        params = {**config.XGB_PARAMS, "scale_pos_weight": scale_pos_weight}

        self.model = xgb.XGBClassifier(**params)

        t0 = time.time()
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        train_time = time.time() - t0

        best_iteration = getattr(self.model, "best_iteration", config.XGB_PARAMS["n_estimators"])
        print(f"         Trained in {train_time:.1f}s  |  best_iteration={best_iteration}")

        # ── Feature importance ────────────────────────────────────────────
        feature_names = self.pipeline.feature_names()
        importances   = self.model.feature_importances_
        fi_pairs      = sorted(zip(feature_names, importances),
                               key=lambda x: x[1], reverse=True)

        print(f"\n         Top 10 features by importance:")
        for fname, fimp in fi_pairs[:10]:
            bar = "#" * int(fimp * 200)
            print(f"           {fname:<25} {fimp:.4f}  {bar}")

        # ── Save metadata ─────────────────────────────────────────────────
        self.metadata = {
            "train_rows":        int(len(train_df)),
            "val_rows":          int(len(val_df)),
            "n_fraud_train":     int(n_pos),
            "n_legit_train":     int(n_neg),
            "scale_pos_weight":  float(scale_pos_weight),
            "best_iteration":    int(best_iteration),
            "train_time_sec":    round(train_time, 2),
            "feature_names":     feature_names,
            "top_features":      [(f, round(float(i), 4)) for f, i in fi_pairs[:10]],
            "xgb_params":        {k: v for k, v in params.items() if k != "scale_pos_weight"},
        }

        return self.metadata

    def save(self, model_path: Path, pipeline_path: Path, metadata_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_path)
        self.pipeline.save(pipeline_path)
        with open(metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=2)
        print(f"\n  Saved model     -> {model_path}")
        print(f"  Saved pipeline  -> {pipeline_path}")
        print(f"  Saved metadata  -> {metadata_path}")

    def load(self, model_path: Path, pipeline_path: Path) -> None:
        self.model = joblib.load(model_path)
        self.pipeline.load(pipeline_path)

    def predict_proba(self, df) -> np.ndarray:
        feat = self.pipeline.transform(df)
        X, _ = get_feature_matrix(feat, self.pipeline)
        return self.model.predict_proba(X)[:, 1]
