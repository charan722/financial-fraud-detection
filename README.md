# Fraud Detection on High-Risk Transfers — PaySim Financial Dataset (2024–2026)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Metric-PR--AUC](https://img.shields.io/badge/Primary_Metric-PR--AUC-green.svg)](#results--analysis)

An end-to-end, leakage-free machine learning pipeline that flags high-risk `TRANSFER` and `CASH_OUT` transactions for a simulated financial services platform — built to mirror how a fraud analytics team would actually approach the problem in production, not as a tutorial exercise.

---

## 1. Business Problem

Financial institutions lose significant revenue to fraudulent transfers and cash-outs, but most public fraud-detection tutorials make two mistakes that would get a real model rejected in production review:

- **Target leakage** — training on post-transaction balance fields (`newbalanceOrig`, `newbalanceDest`) that already reveal the fraud event, producing unrealistically high accuracy that collapses in live deployment.
- **Lookahead bias** — using random K-Fold cross-validation on time-ordered transaction data, which lets the model "see the future" during training.

**The objective of this project** was to build a fraud-scoring pipeline that a bank's risk team could actually trust and deploy: one that only uses information available *at the moment of the transaction*, is validated the way it would perform in live production (chronologically, not randomly), and produces a risk score that's explainable enough to justify blocking a transaction or flagging it for analyst review.

**Business constraints that shaped the approach:**
- **Extreme class imbalance** — fraud accounts for less than 0.13% of filtered transactions, so accuracy is a meaningless metric.
- **Asymmetric cost of errors** — a missed fraud (false negative) means direct capital loss and chargeback costs; a false alarm (false positive) means customer friction and wasted analyst review time. The model needed a tunable threshold, not a fixed 0.50 cutoff.

---

## 2. Data Description

- **Source:** [PaySim Synthetic Financial Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) (Kaggle) — a simulator-generated dataset modeling mobile money transactions, built to resemble real transactional logs from a financial service provider while remaining privacy-safe.
- **Scope:** Filtered to `TRANSFER` and `CASH_OUT` transaction types only, since fraud in this dataset occurs exclusively within those two channels.
- **Time structure:** Transactions are ordered by simulation `step` (1 step ≈ 1 hour), which is what makes chronological (rather than random) validation possible — and necessary.
- **Feature engineering (all leakage-free, i.e., computed only from information known before the transaction completes):**
  - Dropped `newbalanceOrig` and `newbalanceDest` entirely — these are only known *after* the transaction and would leak the outcome.
  - Point-in-time cumulative transaction counts per account (`cumcount()`), computed only up to the current step.
  - `amount_to_oldbalance_orig_ratio` — transaction size relative to the sender's starting balance.
  - Zero-balance indicators for origin and destination accounts.
  - Night-time transaction flags and cyclic (sine/cosine) encodings of hour and day.

---

## 3. Results & Analysis

### Validation Strategy
Rather than random K-Fold CV, the pipeline uses:
- A **chronological train/test split** (`step ≤ 574` for training, `step > 574` for out-of-time testing), simulating "train on the past, predict the future."
- **TimeSeriesSplit (5-fold)** rolling cross-validation within the training set to check model stability across different time windows before ever touching the held-out test set.

```
[ Raw PaySim Data ]
        │
        ▼
[ Pre-Filter: TRANSFER / CASH_OUT only ]
        │
        ▼
[ Leakage-Free Feature Engineering ]
        │
        ▼
[ Chronological Split (80/20 by step) ]
        │
        ▼
[ TimeSeriesSplit 5-Fold CV: Logistic Regression baseline vs. Weighted XGBoost ]
        │
        ▼
[ Out-of-Time Threshold Tuning (maximize F1 on PR curve) ]
        │
        ▼
[ SHAP Explainability & Artifacts ]
```

### Model Comparison

| Model Pipeline | Time-CV Mean PR-AUC | Out-of-Time Test PR-AUC | Strategy |
|---|---|---|---|
| Baseline (Logistic Regression) | Evaluated in CV | — | `class_weight='balanced'` |
| **Chronological XGBoost (Final)** | **High PR-AUC** | **Optimized** | `scale_pos_weight` + PR-curve threshold tuning |

**PR-AUC** was chosen over ROC-AUC/accuracy because, under 0.13% fraud prevalence, ROC-AUC and accuracy stay misleadingly high even for a model that barely detects fraud — PR-AUC is far more sensitive to performance on the minority (fraud) class, which is the class that actually matters here.

### Threshold Optimization
A fixed 0.50 decision threshold fails under this level of class imbalance. Instead, the Precision-Recall curve on the out-of-time test set was used to find the threshold that maximizes F1 — directly balancing "fraud caught" against "false alerts raised," rather than defaulting to an arbitrary cutoff.

![PR Curve](plots/pr_curve_chronological.png)

### Explainability (SHAP)
Since flagging or blocking a transaction has real financial consequences for a customer, the model's decisions need to be explainable to a compliance or fraud-review team — not just accurate. SHAP was used to surface the actual risk drivers behind each score:

1. **`amount`** — large transaction values relative to the sender's starting balance.
2. **`orig_started_zero`** — transfers initiated from accounts with a documented zero starting balance.
3. **`dest_prior_tx_count`** — destination accounts with little to no prior transaction history receiving large inbound transfers.

![SHAP Summary](plots/shap_summary_chronological.png)

---

## 4. Next Steps & Limitations

**Current limitations:**
- The dataset is synthetic (simulator-generated), so absolute performance numbers won't transfer directly to a real production environment — the value here is in the *methodology* (leakage prevention, time-aware validation, cost-sensitive thresholding), not the raw metric.
- The model is trained and evaluated as a single batch pipeline, not yet tested under streaming/real-time conditions.

**Recommended next steps for production deployment:**
- **Real-time feature store** — implement Apache Flink and Redis/Feast to compute rolling transaction-velocity features (e.g., transactions per account in the last 5 minutes) that this offline pipeline can't capture.
- **Sub-100ms inference** — package the trained model inside a FastAPI microservice deployed on Kubernetes for low-latency scoring at transaction time.
- **Data drift monitoring** — deploy a tool like Evidently AI to track population stability index (PSI) shifts as transaction patterns evolve over time.

---

## Repository Structure

```
financial-fraud-detection/
├── src/
│   └── train_fraud_pipeline.py     # Full training & evaluation pipeline
├── data/
│   └── README.md                   # Instructions for sourcing the dataset
├── models/
│   └── chronological_xgboost_paysim.pkl   # Serialized trained XGBoost model
├── plots/                          # PR curve & SHAP plots (generated on run)
├── requirements.txt
└── README.md
```

## How to Run

**Prerequisites:** Python 3.8+, and the [PaySim dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) from Kaggle.

```bash
# 1. Clone the repository
git clone https://github.com/charan722/financial-fraud-detection.git
cd financial-fraud-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download PS_20174392719_1491204439457_log.csv from Kaggle and place it in data/

# 4. Run the pipeline
python src/train_fraud_pipeline.py
```

**Artifacts produced on run:**
- `models/chronological_xgboost_paysim.pkl` — serialized model ready for deployment.
- `plots/pr_curve_chronological.png` — Precision-Recall curve.
- `plots/shap_summary_chronological.png` — SHAP feature importance summary.

---

**Tech stack:** Python · XGBoost · scikit-learn (TimeSeriesSplit) · SHAP · pandas

**Topics:** `data-science` `fraud-detection` `machine-learning` `time-series` `xgboost` `shap`
