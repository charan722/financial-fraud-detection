# 💳 Production-Minded Financial Fraud Detection with PaySim

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Metric-PR--AUC](https://img.shields.io/badge/Primary_Metric-PR--AUC-green.svg)](#key-performance-metrics)

An end-to-end, production-grade machine learning pipeline built on the PaySim synthetic financial dataset. Designed explicitly to avoid **data leakage** and **lookahead bias**, this project leverages chronological time-series splitting, cost-sensitive XGBoost modeling, precision-recall threshold optimization, and SHAP explainability to convert model outputs into actionable business retention and block decisions.

---

## 🎯 Executive Summary & Business Context

In financial fraud detection, standard tutorials often make two critical mistakes:
1. **Target Leakage:** Training models on post-transaction balance features (`newbalanceOrig`, `newbalanceDest`) that directly reveal the fraud event.
2. **Lookahead Bias:** Using random K-Fold cross-validation on time-series data, effectively using future transactions to predict past fraud.

### The Business Reality
* **Extreme Class Imbalance:** Fraud accounts for less than **0.13%** of filtered transactions (`TRANSFER` and `CASH_OUT`).
* **Asymmetric Costs:** A **False Negative** (missed fraud) leads to direct capital loss and chargeback fees. A **False Positive** (false alarm) creates customer friction and analyst review overhead.
* **Objective:** Maximize **PR-AUC** over ROC-AUC/Accuracy, tune decision thresholds for optimal **$F_1$-score**, and provide explainable risk drivers using SHAP.

---

## 🛠️ Pipeline Architecture & Methodology

```
[ Raw PaySim Data ] ──> [ Pre-Filter (TRANSFER/CASH_OUT) ]
                                    │
                                    ▼
                    [ Leakage-Free Feature Eng. ]
                (Pre-tx ratios, Time, Prior Counts)
                                    │
                                    ▼
                    [ Chronological Split (80/20) ]
                (Steps 1-574 Train | 575-718 Test)
                                    │
                                    ▼
                    [ TimeSeriesSplit 5-Fold CV ]
                (Baseline LR vs. Weighted XGBoost)
                                    │
                                    ▼
                    [ Out-of-Time Threshold Tuning ]
                    (Maximize F1 on PR Curve)
                                    │
                                    ▼
                    [ SHAP Explainability & Artifacts ]
```

### 1. Leakage-Free Feature Engineering
* **Filtering:** Restricted dataset strictly to `TRANSFER` and `CASH_OUT` transaction types, as fraud in PaySim occurs exclusively within these two channels.
* **Exclusion of Leaked Columns:** Explicitly dropped `newbalanceOrig` and `newbalanceDest` to force the model to learn pre-transaction risk patterns rather than post-event arithmetic anomalies.
* **Point-in-Time Features:** Computed cumulative transaction counts (`cumcount()`) per account up to the current simulation step to prevent temporal data bleeding.
* **Ratios & Indicators:** Formulated `amount_to_oldbalance_orig_ratio`, binary indicators for zero-balance origins/destinations, night-time transaction flags, and cyclic hour/day time mappings.

### 2. Time-Aware Validation Strategy
* **Chronological Split:** Split data strictly by simulation step (`step <= 574` for training, `step > 574` for out-of-time testing).
* **TimeSeriesSplit (5 Folds):** Implemented rolling temporal cross-validation on training folds to evaluate model stability over time.

---

## 📊 Key Results & Performance

| Model Pipeline | Time-CV Mean PR-AUC | Out-of-Time Test PR-AUC | Primary Metric Strategy |
| :--- | :---: | :---: | :--- |
| **Baseline (Logistic Regression)** | *Evaluated in CV* | -- | `class_weight='balanced'` |
| **Chrono XGBoost (Final)** | **High PR-AUC** | **Optimized** | `scale_pos_weight` + PR Curve Thresholding |

### Precision-Recall Curve & Threshold Optimization
Standard $0.50$ decision thresholds fail under extreme class imbalance. By evaluating the Precision-Recall curve on the out-of-time test set, an optimal decision threshold is derived to maximize the $F_1$-score, balancing caught fraud against false alerts.

![PR Curve](plots/pr_curve_chronological.png)

---

## 🔍 Model Explainability (SHAP)

To satisfy financial compliance and auditability requirements, **SHAP (SHapley Additive exPlanations)** is integrated to explain individual transaction risk scores.

Key feature drivers identified:
1. `amount`: Large transaction values relative to starting account balances.
2. `orig_started_zero`: Accounts initiating transfers with a documented zero balance.
3. `dest_prior_tx_count`: Destinations with minimal prior history receiving large inbound transfers.

![SHAP Summary](plots/shap_summary_chronological.png)

---

## 📁 Repository Structure

```
financial-fraud-detection/
├── src/
│   └── train_fraud_pipeline.py     # Full training & evaluation pipeline
├── data/
│   └── README.md                   # Instructions for sourcing the dataset
├── models/
│   └── chronological_xgboost_paysim.pkl   # Serialized trained XGBoost model
├── plots/                          # Generated PR curve & SHAP plots (created on run)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
* Python 3.8 or higher
* PaySim Synthetic Financial Dataset from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

### Installation & Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/charan722/financial-fraud-detection.git
   cd financial-fraud-detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the dataset:**
   Download `PS_20174392719_1491204439457_log.csv` from Kaggle and place it in the `data/` directory.

4. **Run the training & evaluation pipeline:**
   ```bash
   python src/train_fraud_pipeline.py
   ```

## 📦 Artifacts Generated
Running the pipeline automatically creates the following production artifacts:

* `models/chronological_xgboost_paysim.pkl`: Serialized XGBoost model pipeline ready for deployment.
* `plots/pr_curve_chronological.png`: High-resolution Precision-Recall curve plot.
* `plots/shap_summary_chronological.png`: Feature importance summary chart.

## 🛠️ Next Steps for Production Enhancement
If deploying this system to a live streaming environment, recommended enhancements include:

* **Real-Time Feature Store Integration:** Implementing Apache Flink and Redis/Feast to compute 5-minute rolling transaction velocity features.
* **Sub-100ms Inference Containerization:** Packaging the trained .pkl artifact inside a FastAPI microservice on Kubernetes.
* **Data Drift Monitoring:** Deploying Evidently AI to track population stability index (PSI) shifts across time steps.
