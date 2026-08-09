"""
Credit Card Fraud Detection - Hyperparameter Tuning Pipeline
Performs RandomizedSearchCV and GridSearchCV on Random Forest and Gradient Boosting models
to maximize F1-Score and PR-AUC on model_training_dataset.csv.
"""

import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(r"C:\Users\prass\.gemini\antigravity-ide\brain\29eef724-1513-490a-9b9c-50e5de9ab179")

# Load data and preprocessing encoders
encoders = joblib.load(BASE_DIR / "feature_encoders.pkl")
df = pd.read_csv("model_training_dataset.csv")

DROP_COLS = ["Transaction_ID", "Customer_ID", "Card_Number", "Timestamp", "Previous_Timestamp"]
X = df.drop(columns=[c for c in DROP_COLS if c in df.columns] + ["Fraud_Label"]).copy()
y = df["Fraud_Label"].copy()

for col, le in encoders.items():
    if col in X.columns:
        X[col] = le.transform(X[col].astype(str))

# Stratified Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("================================================================")
print("     HYPERPARAMETER TUNING PIPELINE (Randomized & Grid Search)  ")
print("================================================================")
print(f"Train Set: {len(X_train):,} samples | Test Set: {len(X_test):,} samples\n")


def evaluate_predictions(name, model, X_te, y_te):
    """Utility to evaluate a fitted model on test set."""
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else y_pred

    acc = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec = recall_score(y_te, y_pred, zero_division=0)
    f1 = f1_score(y_te, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_te, y_proba)
    pr_auc = average_precision_score(y_te, y_proba)

    return {
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4),
        "PR-AUC": round(pr_auc, 4),
    }


results = []

# ============================================================
# 1. RANDOM FOREST — RandomizedSearchCV & GridSearchCV
# ============================================================
print("--- 1. RANDOM FOREST TUNING ---")

# A. Baseline RF
rf_base = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
rf_base.fit(X_train, y_train)
results.append(evaluate_predictions("RF (Default)", rf_base, X_test, y_test))

# B. RandomizedSearchCV
param_dist_rf = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "class_weight": ["balanced", "balanced_subsample"],
}

print("Running RandomizedSearchCV for Random Forest (15 iterations, 3-fold CV)...")
t0 = time.time()
rf_random = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_dist_rf,
    n_iter=15,
    scoring="f1",
    cv=3,
    random_state=42,
    n_jobs=-1,
)
rf_random.fit(X_train, y_train)
print(f"RandomizedSearchCV done in {time.time() - t0:.1f}s | Best Params: {rf_random.best_params_}")
results.append(evaluate_predictions("RF (RandomSearch)", rf_random.best_estimator_, X_test, y_test))

# C. GridSearchCV (Focused grid around best parameters)
best_rf_p = rf_random.best_params_
param_grid_rf = {
    "n_estimators": [best_rf_p.get("n_estimators", 200)],
    "max_depth": [best_rf_p.get("max_depth", 20), 25],
    "min_samples_split": [best_rf_p.get("min_samples_split", 5)],
    "min_samples_leaf": [best_rf_p.get("min_samples_leaf", 2)],
    "class_weight": [best_rf_p.get("class_weight", "balanced")],
}

print("Running GridSearchCV for Random Forest (focused grid, 3-fold CV)...")
t0 = time.time()
rf_grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid_rf,
    scoring="f1",
    cv=3,
    n_jobs=-1,
)
rf_grid.fit(X_train, y_train)
print(f"GridSearchCV done in {time.time() - t0:.1f}s | Best Params: {rf_grid.best_params_}")
results.append(evaluate_predictions("RF (GridSearch)", rf_grid.best_estimator_, X_test, y_test))

# ============================================================
# 2. GRADIENT BOOSTING — RandomizedSearchCV & GridSearchCV
# ============================================================
print("\n--- 2. GRADIENT BOOSTING TUNING ---")

# A. Baseline GB
gb_base = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
gb_base.fit(X_train, y_train)
results.append(evaluate_predictions("GB (Default)", gb_base, X_test, y_test))

# B. RandomizedSearchCV
param_dist_gb = {
    "n_estimators": [100, 200],
    "learning_rate": [0.03, 0.05, 0.1, 0.15],
    "max_depth": [4, 6, 8],
    "subsample": [0.7, 0.85, 1.0],
}

print("Running RandomizedSearchCV for Gradient Boosting (10 iterations, 3-fold CV)...")
t0 = time.time()
gb_random = RandomizedSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_distributions=param_dist_gb,
    n_iter=10,
    scoring="f1",
    cv=3,
    random_state=42,
    n_jobs=-1,
)
gb_random.fit(X_train, y_train)
print(f"RandomizedSearchCV done in {time.time() - t0:.1f}s | Best Params: {gb_random.best_params_}")
results.append(evaluate_predictions("GB (RandomSearch)", gb_random.best_estimator_, X_test, y_test))

# C. GridSearchCV (Focused grid around best GB params)
best_gb_p = gb_random.best_params_
param_grid_gb = {
    "n_estimators": [best_gb_p.get("n_estimators", 100), 150],
    "learning_rate": [best_gb_p.get("learning_rate", 0.1)],
    "max_depth": [best_gb_p.get("max_depth", 6)],
    "subsample": [best_gb_p.get("subsample", 0.85)],
}

print("Running GridSearchCV for Gradient Boosting (focused grid, 3-fold CV)...")
t0 = time.time()
gb_grid = GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_grid=param_grid_gb,
    scoring="f1",
    cv=3,
    n_jobs=-1,
)
gb_grid.fit(X_train, y_train)
print(f"GridSearchCV done in {time.time() - t0:.1f}s | Best Params: {gb_grid.best_params_}")
results.append(evaluate_predictions("GB (GridSearch)", gb_grid.best_estimator_, X_test, y_test))

# ============================================================
# RESULTS COMPARISON & SUMMARY
# ============================================================
results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)

print("\n================================================================")
print("             HYPERPARAMETER TUNING BENCHMARK RESULTS            ")
print("================================================================")
print(results_df.to_string(index=False))

# Identify overall winner
winner_row = results_df.iloc[0]
winner_name = winner_row["Model"]
print(f"\nOverall Winner: {winner_name} (F1-Score: {winner_row['F1-Score']:.4f}, PR-AUC: {winner_row['PR-AUC']:.4f})")

# Save overall best model
model_dict = {
    "RF (Default)": rf_base,
    "RF (RandomSearch)": rf_random.best_estimator_,
    "RF (GridSearch)": rf_grid.best_estimator_,
    "GB (Default)": gb_base,
    "GB (RandomSearch)": gb_random.best_estimator_,
    "GB (GridSearch)": gb_grid.best_estimator_,
}

best_tuned_model = model_dict[winner_name]
joblib.dump(best_tuned_model, BASE_DIR / "best_tuned_fraud_model.pkl")
print(f"Saved best hyperparameter tuned model to '{BASE_DIR / 'best_tuned_fraud_model.pkl'}'!")

# --- PLOT: Default vs RandomizedSearchCV vs GridSearchCV Comparison ---
plt.figure(figsize=(12, 6))
metrics_plot = ["Precision", "Recall", "F1-Score", "PR-AUC"]
plot_df = results_df.melt(id_vars=["Model"], value_vars=metrics_plot, var_name="Metric", value_name="Score")

ax = sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set1", edgecolor="black")
plt.title("Default vs RandomizedSearchCV vs GridSearchCV Benchmark", fontsize=14, fontweight="bold", pad=15)
plt.ylim(0, 1.15)
plt.ylabel("Performance Score", fontsize=11)
plt.xticks(rotation=15, fontsize=10)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(
            f"{h:.2f}",
            (p.get_x() + p.get_width() / 2.0, h),
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90,
            xytext=(0, 3),
            textcoords="offset points",
        )

plt.tight_layout()
tuning_chart_path = ARTIFACT_DIR / "hyperparameter_tuning_benchmark.png"
plt.savefig(tuning_chart_path, dpi=300)
plt.close()
print(f"Saved tuning benchmark chart to {tuning_chart_path}")
print("================================================================\n")
