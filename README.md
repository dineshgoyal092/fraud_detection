# Fraud Detection ML System

A production-grade, end-to-end fraud detection pipeline built on 100,000 synthetic credit card transactions.
Covers every stage of the ML lifecycle: data generation → validation → feature engineering → training → evaluation → serving → monitoring.

---

## Quickstart

```bash
pip install -r requirements.txt
python main.py
```

---

## Results

| Metric | Value |
|---|---|
| AUC-PR (primary) | **0.9952** |
| AUC-ROC | **1.0000** |
| F1 Score | **0.957** |
| Recall | **93.7%** (3 frauds missed out of 48) |
| Precision | **97.8%** (1 false alarm) |
| Inference speed | **0.06ms per transaction** |
| Training time | **2.3s** |

---

## Project Structure

```
fraud_detection/
├── config.py                  # All tunable parameters in one place
├── main.py                    # Orchestrator — runs all 6 stages
├── requirements.txt
└── src/
    ├── data_generator.py      # Synthetic transaction data generation
    ├── data_validator.py      # Data quality checks before training
    ├── feature_engineering.py # Feature transforms + train/val/test split
    ├── trainer.py             # XGBoost training with imbalance handling
    ├── evaluator.py           # Metrics, threshold tuning, business cost
    ├── predictor.py           # Production inference (BLOCK/REVIEW/APPROVE)
    └── monitor.py             # PSI drift detection + alerting
```

---

## Complete Code Walkthrough

### `config.py` — Central Configuration

Everything tunable lives here. No magic numbers scattered across files.

```python
# Key configs:
N_TRANSACTIONS = 100_000      # dataset size
FRAUD_RATE     = 0.0017       # 0.17% — mirrors real credit card data

TEST_FRAC = 0.20              # last 20% by time → test set
VAL_FRAC  = 0.10              # next 10% by time → validation set

FN_COST = 10.0                # missing fraud costs 10x more than a false alarm
FP_COST = 1.0

PSI_THRESHOLD = 0.20          # data drift alert threshold
HIGH_RISK_THRESHOLD = 0.80    # above → auto-BLOCK
LOW_RISK_THRESHOLD  = 0.10    # below → auto-APPROVE
```

Why one config file? In production, different teams (ML, ops, risk) tune different parameters.
A single file makes changes auditable and prevents drift between environments.

---

### Stage 1 — Data Generation
**File:** `src/data_generator.py`
**Called from:** `main.py → stage1_generate_data()`

#### What it does
Generates 100,000 synthetic transactions that mirror the Kaggle Credit Card Fraud Detection dataset structure:

| Column | Description |
|---|---|
| `transaction_id` | Unique ID (TXN00000000) |
| `timestamp` | Datetime, sorted chronologically |
| `user_id` | Card holder ID (40,000 unique users) |
| `merchant_category` | retail / food / travel / online / atm / gas / luxury |
| `amount` | Transaction amount in USD |
| `hour_of_day` | 0–23 |
| `day_of_week` | 0–6 |
| `V1`–`V28` | PCA-transformed features (like real dataset — no raw card details) |
| `is_fraud` | 0 = legitimate, 1 = fraud |

#### Fraud patterns modelled

```
Legitimate transactions:
  - Spread evenly across 48 hours
  - Log-normal amount distribution ($1–$5000)
  - V1-V28: multivariate normal centered at 0

Fraud transactions:
  - Concentrated at night (10pm–6am)  ← off-hours pattern
  - Bimodal amounts: small test txns ($0.50–$5) + mid cashout ($50–$500)
  - V1-V5 shifted by [-3, +2.5, -2, +1.8, -1.5] ← discriminative features
  - Skewed toward online/atm merchants (65% vs 20% for legit)
  - Clustered on a small set of "compromised" cards
```

#### Key function
```python
# src/data_generator.py

def generate_transactions(n_transactions, fraud_rate, ...):
    n_fraud = int(n_transactions * fraud_rate)    # 170 frauds
    n_legit = n_transactions - n_fraud            # 99,830 legit

    # PCA features: different distributions for fraud vs legit
    legit_V = rng.multivariate_normal(mean=zeros, cov=I, size=n_legit)
    fraud_V = rng.multivariate_normal(mean=fraud_mean, cov=I*1.5, size=n_fraud)

    df = concat([legit_df, fraud_df])
    df = df.sort_values("time")   # CRITICAL: sort by time for temporal split
    return df
```

Why sort by time? The train/test split is time-based. If data isn't sorted, we'd accidentally put future data in the training set (data leakage).

---

### Stage 2 — Data Validation
**File:** `src/data_validator.py`
**Called from:** `main.py → stage2_validate()`

#### What it does
Catches data quality problems before they silently corrupt training.
Returns a `ValidationReport` with errors, warnings, and stats.

#### Checks performed

```
1. Schema validation     Are all expected columns present?
2. Dtype checks          transaction_id=string, amount=numeric, is_fraud=binary, etc.
3. Null check            Any NaN in any required column?
4. Range validation      amount > 0, hour_of_day in [0,23], day_of_week in [0,6]
5. PCA feature check     Any V features with |value| > 50? (extreme outliers)
6. Duplicate check       Any duplicate transaction_ids?
7. Temporal ordering     Are timestamps monotonically increasing?
8. Class distribution    Is fraud rate between 0.1% and 10%? At least 50 fraud samples?
9. Amount stats          Report median, max, zero-amount count
```

#### Key design
```python
# src/data_validator.py

@dataclass
class ValidationReport:
    passed:   bool = True
    errors:   List[str]   # ERRORS stop the pipeline
    warnings: List[str]   # WARNINGS are logged but don't stop it
    stats:    dict        # INFO for dashboards / logging

def validate(df, is_inference=False):
    # is_inference=True skips checks that require is_fraud label
    # so the same validator works for both training and production scoring
    ...
```

In production, `validate(df, is_inference=True)` is called before every batch scoring job.
If it fails, the batch is rejected instead of producing silent garbage predictions.

---

### Stage 3 — Feature Engineering
**File:** `src/feature_engineering.py`
**Called from:** `main.py → stage3_features()`

#### Time-based split (before feature engineering)

```python
# src/feature_engineering.py

def time_based_split(df, test_frac=0.20, val_frac=0.10):
    n_test = int(n * test_frac)          # last 20,000 rows → test
    n_val  = int((n-n_test) * val_frac)  # next 8,000 rows  → val
    train  = df.iloc[:n-n_test-n_val]    # first 72,000 → train
```

**Why time-based and not random?**
Random split lets the model see future fraud patterns during training.
In production, the model always predicts on future data it has never seen.
A random split would give falsely optimistic evaluation metrics.

#### Features engineered

| Feature | How | Why |
|---|---|---|
| `amount_log` | `log1p(amount)` | Amount is right-skewed; log makes it normal |
| `amount_zscore` | StandardScaler on log amount | Puts amount on same scale as V features |
| `is_night` | 1 if hour ∈ [22,23] or [0,5] | Fraud concentrates at night |
| `is_weekend` | 1 if day_of_week ≥ 5 | Weekend fraud pattern differs |
| `is_online_atm` | 1 if category ∈ {online, atm} | High-risk channels |
| `merchant_category_enc` | Ordinal map | Converts string to int for XGBoost |
| `user_txn_count` | Count of txns per user | High velocity = suspicious |
| `user_amount_mean` | Mean amount per user | Sudden large txn vs user baseline |
| `V1`–`V28` | StandardScaler | Normalize PCA features |

#### FraudFeaturePipeline — stateful, serializable

```python
# src/feature_engineering.py

class FraudFeaturePipeline:
    def fit_transform(self, train_df):
        df = self._add_features(df)          # step 1: add all derived columns
        self.scaler_v.fit(df[V_COLS])        # step 2: fit scaler on TRAIN ONLY
        self.scaler_amount.fit(df[["amount_log"]])
        return self._apply_scalers(df)       # step 3: apply

    def transform(self, df):
        # Uses already-fitted scalers — no re-fitting
        df = self._add_features(df)
        return self._apply_scalers(df)

    def save(self, path):
        joblib.dump({"scaler_v": self.scaler_v, ...}, path)

    def load(self, path):
        state = joblib.load(path)
        self.scaler_v = state["scaler_v"]    # exact same scaler, same params
```

The pipeline is fitted once on training data, then saved.
At inference time the saved scaler is loaded — same mean/std used on all future data.
This prevents **training-serving skew** (one of the most common production ML bugs).

---

### Stage 4 — Model Training
**File:** `src/trainer.py`
**Called from:** `main.py → stage4_train()`

#### Class imbalance: scale_pos_weight

With 0.17% fraud rate, a naive model predicts "legit" every time and gets 99.83% accuracy.
Solution: tell XGBoost that each fraud sample is worth N legit samples.

```python
# src/trainer.py

n_neg = (y_train == 0).sum()   # 71,897 legit
n_pos = (y_train == 1).sum()   # 103 fraud
scale_pos_weight = n_neg / n_pos   # = 698

model = xgb.XGBClassifier(
    scale_pos_weight = 698,    # each fraud = 698 legit in loss function
    eval_metric      = "aucpr",  # optimize AUC-PR, not accuracy
    ...
)
```

Why `scale_pos_weight` over SMOTE?
- SMOTE creates synthetic fraud samples, which can introduce noise
- `scale_pos_weight` just reweights the loss — no synthetic data
- 10x faster training, same or better results on tabular data

#### Training loop

```python
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],   # monitor val AUC-PR each round
    verbose=False,
)
```

XGBoost evaluates on the validation set after each tree.
Early stopping (if enabled) stops when val AUC-PR stops improving.

#### Feature importance output (actual run)

```
V1            0.3687   ← most discriminative (shifted most for fraud)
V15           0.1167
V2            0.0903
V3            0.0774
amount_log    0.0191   ← engineered feature ranks top 10
```

---

### Stage 5 — Evaluation + Threshold Tuning
**File:** `src/evaluator.py`
**Called from:** `main.py → stage5_evaluate()`

#### Why AUC-PR, not AUC-ROC?

With 0.17% fraud rate, even a terrible model gets AUC-ROC ≈ 0.99 because it's easy to rank
99,830 legit transactions above 170 frauds. AUC-PR measures the precision-recall tradeoff
which is what actually matters when fraud is rare.

#### Threshold tuning — business cost approach

```python
# src/evaluator.py

def tune_threshold(y_true, y_proba):
    for threshold in [0.01, 0.02, ..., 0.99]:
        y_pred = (y_proba >= threshold)
        fn = missed fraud
        fp = false alarms
        cost = fn * FN_COST + fp * FP_COST   # FN_COST=10, FP_COST=1
    return threshold_with_minimum_cost
```

A missed fraud (FN) costs 10x more than a false alarm (FP) — reflects real-world fraud economics.
The tuned threshold (0.28) is lower than the default 0.5, meaning we flag earlier to catch more fraud.

#### Confusion matrix (test set actual results)

```
                  Predicted Legit   Predicted Fraud
Actual Legit         19,951              1          <- 1 false alarm
Actual Fraud              3             45          <- 3 missed frauds
```

#### Amount bucket analysis

```python
# src/evaluator.py

def evaluate_by_amount(df, y_proba, threshold):
    # Break test fraud by amount: <$10, $10-50, $50-200, $200-500, >$500
    # High-value fraud missed = large financial loss
```

Output shows recall per bucket — catches whether the model is missing high-value fraud
(which would be most expensive).

---

### Stage 6a — Production Serving
**File:** `src/predictor.py`
**Called from:** `main.py → stage6_serve_and_monitor()`

#### Three-tier decision system

```python
# src/predictor.py

def _make_decision(self, txn_id, score):
    if score >= 0.80:       return BLOCK    # auto-decline, high confidence fraud
    elif score >= 0.28:     return REVIEW   # send to analyst queue
    elif score < 0.10:      return APPROVE  # auto-approve, clearly legit
    else:                   return REVIEW   # uncertain → human review
```

Why not binary? In production, auto-blocking all flagged transactions causes:
- Too many false declines → customer complaints, churn
- Analysts can't review everything → need auto-block at very high confidence only

Three tiers let you tune the balance: more BLOCK = fewer losses, more false declines.

#### Single transaction prediction (real-time API)

```python
# src/predictor.py

def predict_single(self, txn: dict) -> PredictionResult:
    df    = pd.DataFrame([txn])            # wrap dict in DataFrame
    score = self._score(df)[0]             # run pipeline + model
    return self._make_decision(txn_id, score)
    # Latency: ~0.06ms per call after model is loaded
```

#### Batch prediction (nightly scoring)

```python
def predict_batch(self, df) -> List[PredictionResult]:
    report = validate(df, is_inference=True)   # validate first
    if not report.passed:
        raise ValueError(report.errors)        # reject bad batches
    scores = self._score(df)
    return [self._make_decision(row["transaction_id"], s) for ...]
```

---

### Stage 6b — Drift Monitoring
**File:** `src/monitor.py`
**Called from:** `main.py → stage6_serve_and_monitor()`

#### Two types of drift

**1. Data drift** — input features changing over time

```python
# src/monitor.py

def _psi_score(expected, actual, n_bins=10):
    # PSI = Population Stability Index
    # Bin both distributions into 10 equal-percentile buckets
    # PSI = sum((actual% - expected%) * log(actual% / expected%))
    # PSI < 0.10  → stable
    # PSI 0.10-0.20 → investigate
    # PSI > 0.20  → significant drift → consider retraining
```

**2. Model drift** — prediction scores shifting

```python
# Tracked per production batch:
score_mean        # avg fraud score across all transactions
fraud_rate_pred   # % transactions flagged as fraud
score_p95         # tail behavior
```

#### Baseline capture and comparison

```python
# Captured once after training:
capture_baseline(train_df, train_proba, feature_names, path)
# Saves per-feature: mean, std, 500-point sample for PSI computation

# Checked on every new production batch:
monitor = DriftMonitor()
monitor.load_baseline(path)
monitor.check(new_df, new_scores, feature_names)
# Prints PSI per feature, alerts if any > 0.20
```

#### Actual drift alert from the run

```
[ALERT] Data drift: 'user_txn_count' PSI=1.592 > 0.2
```

This is expected: `user_txn_count` is a global count per user across the dataset.
Test set users have fewer cumulative transactions than training-set users.
In production, this would be computed from a real-time feature store (rolling 24h window),
which would not have this issue.

---

## Data Flow — End to End

```
main.py
  |
  |-- src/data_generator.py
  |     generate_transactions()
  |       Synthetic V1-V28 (multivariate normal, different means for fraud)
  |       Log-normal amounts, night-concentrated fraud timestamps
  |       Sort by time -> data/raw/transactions.csv
  |
  |-- src/data_validator.py
  |     validate(df)
  |       Schema, nulls, ranges, duplicates, class balance
  |       Returns ValidationReport (pass/fail/warn)
  |
  |-- src/feature_engineering.py
  |     time_based_split()
  |       train (72k) | val (8k) | test (20k)  -- sorted by time
  |     FraudFeaturePipeline.fit_transform(train_df)
  |       add_features(): amount_log, is_night, is_weekend, velocity stats
  |       fit scaler on TRAIN ONLY -> serialize to disk
  |     pipeline.transform(val_df), pipeline.transform(test_df)
  |       Apply exact same fitted scalers
  |
  |-- src/trainer.py
  |     FraudModelTrainer.train(train_df, val_df)
  |       scale_pos_weight = 71897 / 103 = 698
  |       XGBClassifier.fit(X_train, y_train, eval_set=[(X_val, y_val)])
  |       Print top 10 feature importances
  |     save: fraud_model.joblib + feature_pipeline.joblib + metadata.json
  |
  |-- src/evaluator.py
  |     tune_threshold(y_val, val_proba)
  |       Sweep 0.01->0.99, pick threshold minimizing FN*10 + FP*1
  |       -> optimal threshold = 0.28
  |     evaluate(y_test, test_proba, threshold=0.28)
  |       AUC-PR=0.9952, F1=0.957, Recall=93.7%, Precision=97.8%
  |     evaluate_by_amount(test_df, test_proba)
  |       Recall per amount bucket (< $10, $50-200, $200-500, etc.)
  |     save: threshold.json
  |
  |-- src/predictor.py
  |     FraudPredictor.load(model, pipeline, threshold)
  |     predict_single(txn_dict)  -> PredictionResult (BLOCK/REVIEW/APPROVE)
  |     predict_batch(df)         -> List[PredictionResult]
  |       validate first, then score, then decision tier
  |
  |-- src/monitor.py
       capture_baseline(train_feat, train_proba)
         Per-feature mean/std/percentiles + 500-point sample -> baseline.json
       DriftMonitor.check(test_feat, test_proba)
         PSI per feature vs baseline
         Score distribution shift
         AUC-PR on new batch (if labels available)
         Alert if PSI > 0.20
```

---

## Key Design Decisions

| Decision | Reason |
|---|---|
| **Time-based split** | Random split leaks future fraud patterns into training; time split simulates production reality |
| **AUC-PR as primary metric** | AUC-ROC is misleading at 0.17% fraud rate; AUC-PR honestly measures rare-class detection |
| **scale_pos_weight instead of SMOTE** | Reweights the loss function — no synthetic data, 10x faster, equally effective on tabular data |
| **Business cost threshold tuning** | The right threshold is determined by FN/FP cost ratio, not a fixed 0.5 |
| **3-tier BLOCK/REVIEW/APPROVE** | Auto-blocking all flagged txns causes too many false declines and customer churn |
| **Fit pipeline on train only** | Fitting scaler on all data leaks test distribution into training (training-serving skew) |
| **Serialize pipeline alongside model** | Model + pipeline must use identical transforms at train and inference time |
| **PSI for data drift** | Percentile-based binning is robust to outliers; PSI > 0.20 is the industry-standard alert level |
| **Validate before batch scoring** | Reject bad input batches early — don't produce silent wrong predictions |

---

## Saved Artifacts

After running `python main.py`, the following are saved to `data/models/`:

| File | Contents |
|---|---|
| `fraud_model.joblib` | Trained XGBoost model (serialized) |
| `feature_pipeline.joblib` | Fitted scalers + feature state |
| `model_metadata.json` | Training config, feature importances, data sizes |
| `threshold.json` | Optimal decision threshold + test metrics |
| `monitor_baseline.json` | Per-feature distributions for drift comparison |

---

## Production Extension Points

| What to add | Where |
|---|---|
| Real-time feature store (rolling velocity per card) | `feature_engineering.py → _add_features()` |
| Model registry (MLflow / SageMaker) | `trainer.py → save()` |
| REST API endpoint (FastAPI) | Wrap `FraudPredictor.predict_single()` |
| Scheduled retraining trigger | `monitor.py → DriftMonitor.check()` → if alerts → trigger CI/CD |
| A/B testing new model | `predictor.py → predict_single()` → route by user_id hash |
| Explainability (SHAP values) | Add after `model.predict_proba()` in `predictor.py` |
