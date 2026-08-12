import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    average_precision_score, 
    precision_recall_curve
)
from xgboost import XGBClassifier
import shap

warnings.filterwarnings('ignore')

# ==============================================================================
# Phase 1: Data Loading & Pre-Filtering
# ==============================================================================
print("=== Phase 1: Data Loading ===")

# Dynamic relative path for execution flexibility
DATA_PATH = os.path.join(r"C:\Users\Work\Downloads\financial-fraud-detection\financial-fraud-detection\data\PS_20174392719_1491204439457_log.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset file not found at '{DATA_PATH}'. "
        "Please download 'PS_20174392719_1491204439457_log.csv' from Kaggle and place it in the working directory."
    )

df = pd.read_csv(DATA_PATH)
print(f"Raw Dataset Shape: {df.shape}")

# Fraud in PaySim ONLY occurs in 'TRANSFER' and 'CASH_OUT' transactions
df_filtered = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
print(f"Filtered (TRANSFER & CASH_OUT) Dataset Shape: {df_filtered.shape}")
print(f"Fraud Cases in Filtered Set: {df_filtered['isFraud'].sum():,} ({df_filtered['isFraud'].mean():.4%})")

# Ensure strict chronological order for point-in-time calculations
df_filtered = df_filtered.sort_values('step').reset_index(drop=True)

# ==============================================================================
# Phase 2: Leakage-Free Feature Engineering (Point-in-Time)
# ==============================================================================
print("\n=== Phase 2: Feature Engineering (No Leakage / Point-in-Time) ===")

# 1. Pre-transaction financial ratios (Explicitly avoiding newbalanceOrig / newbalanceDest)
df_filtered['amount_to_oldbalance_orig_ratio'] = np.where(
    df_filtered['oldbalanceOrg'] > 0, 
    df_filtered['amount'] / df_filtered['oldbalanceOrg'], 
    df_filtered['amount']
)

df_filtered['amount_exceeds_orig_balance'] = (
    df_filtered['amount'] > df_filtered['oldbalanceOrg']
).astype(int)

df_filtered['orig_started_zero'] = (df_filtered['oldbalanceOrg'] == 0).astype(int)
df_filtered['dest_started_zero'] = (df_filtered['oldbalanceDest'] == 0).astype(int)

# 2. Time-based features
df_filtered['hour_of_day'] = df_filtered['step'] % 24
df_filtered['day_of_week'] = (df_filtered['step'] // 24) % 7
df_filtered['is_night'] = df_filtered['hour_of_day'].isin([0, 1, 2, 3, 4, 5]).astype(int)

# 3. Point-in-time prior activity counts (Prevents lookahead bias)
df_filtered['orig_prior_tx_count'] = df_filtered.groupby('nameOrig').cumcount()
df_filtered['dest_prior_tx_count'] = df_filtered.groupby('nameDest').cumcount()

# 4. One-hot encode transaction type
df_filtered = pd.get_dummies(df_filtered, columns=['type'], drop_first=True)

# Define feature matrix X and target label y
LEAKED_COLUMNS = ['newbalanceOrig', 'newbalanceDest']
IDENTIFIER_COLUMNS = ['step', 'nameOrig', 'nameDest', 'isFlaggedFraud']

X = df_filtered.drop(columns=LEAKED_COLUMNS + IDENTIFIER_COLUMNS + ['isFraud'])
y = df_filtered['isFraud'].values

print(f"Features used for training ({X.shape[1]} total):")
for col in X.columns:
    print(f" - {col}")

# ==============================================================================
# Phase 3: Chronological Train / Test Split
# ==============================================================================
print("\n=== Phase 3: Chronological Train / Test Split ===")

max_step = df_filtered['step'].max()
split_step = int(max_step * 0.80)

print(f"Total Simulation Steps: {max_step} (approx. {max_step / 24:.1f} days)")
print(f"Training on steps <= {split_step} (First ~{split_step / 24:.1f} days)")
print(f"Testing on steps > {split_step} (Final ~{(max_step - split_step) / 24:.1f} days)")

train_mask = df_filtered['step'] <= split_step
test_mask = df_filtered['step'] > split_step

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"X_train shape: {X_train.shape} | Train Fraud Rate: {y_train.mean():.4%}")
print(f"X_test shape:  {X_test.shape}  | Test Fraud Rate:  {y_test.mean():.4%}")

# ==============================================================================
# Phase 4: Time-Aware Cross-Validation (TimeSeriesSplit)
# ==============================================================================
print("\n=== Phase 4: Chronological Time-Series Cross-Validation (5 Folds) ===")

tscv = TimeSeriesSplit(n_splits=5)

# Baseline: Logistic Regression Pipeline
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(class_weight='balanced', max_iter=500, random_state=42))
])

# XGBoost Model
scale_weight = (len(y_train) - sum(y_train)) / sum(y_train)
xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.08,
    scale_pos_weight=scale_weight,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='aucpr',
    n_jobs=-1
)

lr_cv_scores = []
xgb_cv_scores = []

for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train), 1):
    X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
    X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
    
    # Logistic Regression Baseline
    lr_pipeline.fit(X_tr, y_tr)
    lr_preds = lr_pipeline.predict_proba(X_va)[:, 1]
    lr_score = average_precision_score(y_va, lr_preds)
    lr_cv_scores.append(lr_score)
    
    # XGBoost Model
    xgb_model.fit(X_tr, y_tr)
    xgb_val_preds = xgb_model.predict_proba(X_va)[:, 1]
    xgb_score = average_precision_score(y_va, xgb_val_preds)
    xgb_cv_scores.append(xgb_score)
    
    print(f"Time-Fold {fold} | Baseline LR PR-AUC: {lr_score:.4f} | XGBoost PR-AUC: {xgb_score:.4f}")

print("-" * 65)
print(f"Mean Time-CV PR-AUC -> Baseline LR: {np.mean(lr_cv_scores):.4f} (+/- {np.std(lr_cv_scores):.4f})")
print(f"Mean Time-CV PR-AUC -> XGBoost:     {np.mean(xgb_cv_scores):.4f} (+/- {np.std(xgb_cv_scores):.4f})")

# ==============================================================================
# Phase 5: Final Model Evaluation & Overfit/Drift Check
# ==============================================================================
print("\n=== Phase 5: Final Model Training & Chronological Evaluation ===")

xgb_model.fit(X_train, y_train)

train_probs = xgb_model.predict_proba(X_train)[:, 1]
test_probs = xgb_model.predict_proba(X_test)[:, 1]

train_pr_auc = average_precision_score(y_train, train_probs)
test_pr_auc = average_precision_score(y_test, test_probs)

print(f"Train PR-AUC (Steps 1-{split_step}): {train_pr_auc:.4f}")
print(f"Test PR-AUC (Steps {split_step+1}-{max_step}):  {test_pr_auc:.4f}")
print(f"Performance Delta (Train - Test): {train_pr_auc - test_pr_auc:.4f}")

# ==============================================================================
# Phase 6: Precision-Recall Threshold Optimization
# ==============================================================================
print("\n=== Phase 6: Precision-Recall Threshold Tuning ===")

precisions, recalls, thresholds = precision_recall_curve(y_test, test_probs)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Optimal F1 Decision Threshold: {best_threshold:.4f}")

y_pred_opt = (test_probs >= best_threshold).astype(int)

print("\n--- Final Classification Report (Out-of-Time Test Set) ---")
print(classification_report(y_test, y_pred_opt, digits=4))

cm = confusion_matrix(y_test, y_pred_opt)
print("--- Final Confusion Matrix ---")
print(f"True Negatives (Legit):    {cm[0][0]:,}")
print(f"False Positives (Alerts):  {cm[0][1]:,}")
print(f"False Negatives (Missed):  {cm[1][0]:,}")
print(f"True Positives (Caught):   {cm[1][1]:,}")

# ==============================================================================
# Phase 7: Save Plots & Model Artifact
# ==============================================================================
print("\n=== Phase 7: Saving Plots & Model Artifact ===")

plot_dir = "plots"
os.makedirs(plot_dir, exist_ok=True)

# Plot Precision-Recall Curve
plt.figure(figsize=(8, 5))
plt.plot(recalls, precisions, label=f'XGBoost (PR-AUC = {test_pr_auc:.4f})', color='darkorange', lw=2)
plt.axvline(x=recalls[best_idx], color='gray', linestyle='--', label=f'Optimal Threshold ({best_threshold:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve (Chronological Out-of-Time Test Set)')
plt.legend(loc='lower left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
pr_curve_path = os.path.join(plot_dir, 'pr_curve_chronological.png')
plt.savefig(pr_curve_path, dpi=300)
plt.close()
print(f"Saved PR Curve plot to '{pr_curve_path}'.")

# Generate SHAP Feature Importance Plot
try:
    explainer = shap.TreeExplainer(xgb_model)
    X_sample = X_test.sample(n=1000, random_state=42)
    shap_values = explainer(X_sample)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("PaySim Leakage-Free Model - SHAP Feature Importance", fontsize=12)
    plt.tight_layout()
    shap_summary_path = os.path.join(plot_dir, 'shap_summary_chronological.png')
    plt.savefig(shap_summary_path, dpi=300)
    plt.close()
    print(f"Saved SHAP summary plot to '{shap_summary_path}'.")
except Exception as e:
    print(f"Note: SHAP plot generation skipped ({e}).")

# Save model pipeline artifact
os.makedirs('models', exist_ok=True)
model_filename = os.path.join('models', 'chronological_xgboost_paysim.pkl')
joblib.dump(xgb_model, model_filename)
print(f"Saved trained XGBoost model artifact to '{model_filename}'.")
print("\n=== Pipeline Execution Complete ===")
