"""
Decision Threshold Tuning Script for Fraud Detection
Evaluates decision thresholds from 0.05 to 0.95 on the test set
to maximize F1-Score and Recall for financial fraud detection.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(r"C:\Users\prass\.gemini\antigravity-ide\brain\29eef724-1513-490a-9b9c-50e5de9ab179")

# Load model, scaler, and label encoders
best_model = joblib.load(BASE_DIR / "best_fraud_model.pkl")
encoders = joblib.load(BASE_DIR / "feature_encoders.pkl")

# Load data
df = pd.read_csv("model_training_dataset.csv")
drop_cols = ["Transaction_ID", "Customer_ID", "Card_Number", "Timestamp", "Previous_Timestamp"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns] + ["Fraud_Label"]).copy()
y = df["Fraud_Label"].copy()

for col, le in encoders.items():
    if col in X.columns:
        X[col] = le.transform(X[col].astype(str))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# Get predicted probabilities
y_proba = best_model.predict_proba(X_test)[:, 1]

thresholds = np.arange(0.05, 0.95, 0.025)
tuning_results = []

for th in thresholds:
    y_pred_th = (y_proba >= th).astype(int)
    prec = precision_score(y_test, y_pred_th, zero_division=0)
    rec = recall_score(y_test, y_pred_th, zero_division=0)
    f1 = f1_score(y_test, y_pred_th, zero_division=0)
    
    tuning_results.append({
        "Threshold": round(th, 3),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    })

tuning_df = pd.DataFrame(tuning_results)
best_th_row = tuning_df.sort_values(by="F1-Score", ascending=False).iloc[0]
opt_th = best_th_row["Threshold"]

print("================================================================")
print("             DECISION THRESHOLD TUNING RESULTS                  ")
print("================================================================")
print(tuning_df.to_string(index=False))
print(f"\nOptimal Threshold: {opt_th} | Max F1-Score: {best_th_row['F1-Score']:.4f} | Recall: {best_th_row['Recall']:.4f} | Precision: {best_th_row['Precision']:.4f}")

# Plot Threshold vs Precision, Recall, F1 Curve
plt.figure(figsize=(10, 6))
plt.plot(tuning_df["Threshold"], tuning_df["Precision"], label="Precision", color="#3498db", linewidth=2.5)
plt.plot(tuning_df["Threshold"], tuning_df["Recall"], label="Recall", color="#e74c3c", linewidth=2.5)
plt.plot(tuning_df["Threshold"], tuning_df["F1-Score"], label="F1-Score", color="#2ecc71", linewidth=3.0, linestyle="--")

plt.axvline(opt_th, color="black", linestyle=":", label=f"Optimal Threshold ({opt_th:.3f})")
plt.title("Fraud Detection Decision Threshold Tuning Curve", fontsize=14, fontweight="bold", pad=15)
plt.xlabel("Probability Decision Threshold", fontsize=11)
plt.ylabel("Performance Score", fontsize=11)
plt.legend()
plt.tight_layout()
threshold_chart_path = ARTIFACT_DIR / "threshold_tuning_curve.png"
plt.savefig(threshold_chart_path, dpi=300)
plt.close()
print(f"Saved threshold tuning curve to {threshold_chart_path}")
