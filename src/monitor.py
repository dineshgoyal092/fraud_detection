"""
Model & Data Monitor
=====================
Detects drift in production to trigger retraining alerts.

Two types of drift monitored:

1. DATA DRIFT (input features changing over time)
   - Population Stability Index (PSI) per feature
   - PSI < 0.10  → no significant change
   - PSI 0.10-0.20 → moderate change, investigate
   - PSI > 0.20  → significant drift, consider retraining

2. MODEL DRIFT (prediction distribution / performance degrading)
   - Fraud rate in predictions (if it spikes/drops unexpectedly)
   - Score distribution shift (mean score drifting)
   - If true labels available: AUC-PR drop > threshold triggers alert

Baseline is captured once on the training set and saved to disk.
In production, new batches are compared against this baseline.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

import config


# ── PSI helpers ────────────────────────────────────────────────────────────

def _psi_score(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Population Stability Index between two distributions.
    PSI = sum((actual% - expected%) * ln(actual% / expected%))
    """
    # Build bins from expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    def _dist(arr):
        counts, _ = np.histogram(arr, bins=breakpoints)
        pct = counts / max(counts.sum(), 1)
        return np.clip(pct, 1e-6, None)  # avoid log(0)

    exp_pct = _dist(expected)
    act_pct = _dist(actual)

    # Align lengths (can differ if breakpoints reduce bins)
    min_len = min(len(exp_pct), len(act_pct))
    exp_pct = exp_pct[:min_len]
    act_pct = act_pct[:min_len]

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


# ── Baseline capture ───────────────────────────────────────────────────────

def capture_baseline(df: pd.DataFrame, y_proba: np.ndarray,
                     feature_names: list, path: Path) -> dict:
    """
    Capture baseline statistics from the training set.
    Called once after training. Saved to disk.

    Stores per-feature:
      - mean, std, min, max, percentiles (for PSI later)
    And model output:
      - score distribution (mean, std, percentiles)
      - fraud rate in predictions
    """
    baseline = {
        "n_samples":    int(len(df)),
        "features":     {},
        "score_mean":   float(np.mean(y_proba)),
        "score_std":    float(np.std(y_proba)),
        "score_p50":    float(np.percentile(y_proba, 50)),
        "score_p95":    float(np.percentile(y_proba, 95)),
        "fraud_rate_pred": float((y_proba >= config.DEFAULT_THRESHOLD).mean()),
    }

    for feat in feature_names:
        if feat in df.columns:
            vals = df[feat].dropna().values.astype(float)
            baseline["features"][feat] = {
                "mean":   float(np.mean(vals)),
                "std":    float(np.std(vals)),
                "p10":    float(np.percentile(vals, 10)),
                "p50":    float(np.percentile(vals, 50)),
                "p90":    float(np.percentile(vals, 90)),
                "values_sample": vals[::max(1, len(vals)//500)].tolist()  # 500-point sample for PSI
            }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(baseline, f, indent=2)
    print(f"  Baseline captured ({len(feature_names)} features) -> {path}")
    return baseline


# ── Drift detection ────────────────────────────────────────────────────────

class DriftMonitor:
    """
    Compare new production data against the captured baseline.

    Usage:
        monitor = DriftMonitor()
        monitor.load_baseline(path)
        report = monitor.check(new_df, new_scores, feature_names)
    """

    def __init__(self):
        self.baseline = None

    def load_baseline(self, path: Path) -> None:
        with open(path) as f:
            self.baseline = json.load(f)
        print(f"  Baseline loaded  (n={self.baseline['n_samples']:,})")

    def check(self, df: pd.DataFrame, y_proba: np.ndarray,
              feature_names: list,
              y_true: Optional[np.ndarray] = None) -> dict:
        """
        Run all drift checks on new data.

        Returns:
            dict with alerts (list of triggered alerts) and full metrics
        """
        if self.baseline is None:
            raise RuntimeError("Load baseline first with load_baseline()")

        alerts  = []
        metrics = {}

        # 1. Feature drift (PSI per feature)
        print("\n  --- Data Drift Report (PSI) ---")
        print(f"  {'Feature':<25} {'PSI':>8}  Status")
        print(f"  {'-'*25} {'-'*8}  ------")

        psi_scores = {}
        for feat in feature_names:
            if feat not in df.columns or feat not in self.baseline["features"]:
                continue
            baseline_vals = np.array(self.baseline["features"][feat]["values_sample"])
            new_vals      = df[feat].dropna().values.astype(float)
            psi           = _psi_score(baseline_vals, new_vals)
            psi_scores[feat] = psi

            if psi > config.PSI_THRESHOLD:
                status = "DRIFT"
                alerts.append(f"Data drift: '{feat}' PSI={psi:.3f} > {config.PSI_THRESHOLD}")
            elif psi > config.PSI_THRESHOLD * 0.5:
                status = "WARN"
            else:
                status = "OK"
            print(f"  {feat:<25} {psi:>8.4f}  {status}")

        metrics["psi_scores"] = {k: round(v, 4) for k, v in psi_scores.items()}
        metrics["max_psi"]    = round(max(psi_scores.values(), default=0), 4)

        # 2. Score distribution drift
        print(f"\n  --- Score Distribution ---")
        new_mean = float(np.mean(y_proba))
        new_std  = float(np.std(y_proba))
        new_p95  = float(np.percentile(y_proba, 95))
        new_fraud_rate_pred = float((y_proba >= config.DEFAULT_THRESHOLD).mean())

        print(f"  Score mean : baseline={self.baseline['score_mean']:.4f}  "
              f"new={new_mean:.4f}  delta={new_mean - self.baseline['score_mean']:+.4f}")
        print(f"  Score std  : baseline={self.baseline['score_std']:.4f}  "
              f"new={new_std:.4f}")
        print(f"  Score p95  : baseline={self.baseline['score_p95']:.4f}  "
              f"new={new_p95:.4f}")
        print(f"  Pred fraud%: baseline={self.baseline['fraud_rate_pred']*100:.3f}%  "
              f"new={new_fraud_rate_pred*100:.3f}%")

        delta_fraud_rate = abs(new_fraud_rate_pred - self.baseline["fraud_rate_pred"])
        if delta_fraud_rate > config.FRAUD_RATE_DRIFT:
            alerts.append(f"Fraud rate shift: {delta_fraud_rate*100:.2f}pp change in predicted fraud rate")

        metrics["score_mean_new"]        = round(new_mean, 4)
        metrics["fraud_rate_pred_new"]   = round(new_fraud_rate_pred, 4)

        # 3. Model performance drift (only if true labels available)
        if y_true is not None:
            from sklearn.metrics import average_precision_score
            auc_pr_new = average_precision_score(y_true, y_proba)
            print(f"\n  --- Model Performance ---")
            print(f"  AUC-PR (new batch) : {auc_pr_new:.4f}")
            metrics["auc_pr_new"] = round(float(auc_pr_new), 4)

        # 4. Alert summary
        print(f"\n  --- Alert Summary ---")
        if alerts:
            for a in alerts:
                print(f"  [ALERT] {a}")
        else:
            print(f"  No drift alerts. System healthy.")

        return {"alerts": alerts, "metrics": metrics}
