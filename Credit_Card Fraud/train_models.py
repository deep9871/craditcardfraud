"""
Credit Card Fraud Detection - Machine Learning Model Training & Evaluation Pipeline
Trains and benchmarks 4 ML models on model_training_dataset.csv:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Gradient Boosting Classifier

Evaluates models, saves the best model artifact, and generates evaluation charts.
"""

import json
import os
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Set plot aesthetics
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(r"C:\Users\prass\.gemini\antigravity-ide\brain\29eef724-1513-490a-9b9c-50e5de9ab179")
INPUT_FILE = "model_training_dataset.csv"

DROP_COLS = ["Transaction_ID", "Customer_ID", "Card_Number", "Timestamp", "Previous_Timestamp"]
CATEGORICAL_COLS = ["Merchant", "Merchant_Category", "Location", "Currency", "Device_ID", "Previous_Location"]


def load_and_preprocess_data():
    """Load model dataset and encode categorical features."""
    print(f"Loading '{INPUT_FILE}'...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Dataset Shape: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # Drop non-predictive ID / timestamp string columns
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=cols_to_drop + ["Fraud_Label"]).copy()
    y = df["Fraud_Label"].copy()

    # Encode categorical columns
    label_encoders = {}
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le

    # Save label encoders object
    joblib.dump(label_encoders, BASE_DIR / "feature_encoders.pkl")

    return X, y, label_encoders


def train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_names):
    """Train 4 models and compute benchmark metrics."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            X_train_scaled,
            X_test_scaled,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", max_depth=10, random_state=42),
            X_train,
            X_test,
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
            X_train,
            X_test,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42),
            X_train,
            X_test,
        ),
    }

    results = []
    trained_model_objs = {}
    confusion_matrices = {}
    feature_importances = {}

    for name, (model, X_tr, X_te) in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_tr, y_train)

        # Predictions
        y_pred = model.predict(X_te)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_te)[:, 1]
        else:
            y_proba = y_pred

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)

        results.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "ROC-AUC": roc_auc,
                "PR-AUC": pr_auc,
            }
        )

        trained_model_objs[name] = model
        confusion_matrices[name] = cm

        # Capture feature importances if available
        if hasattr(model, "feature_importances_"):
            feature_importances[name] = pd.Series(model.feature_importances_, index=feature_names).sort_values(
                ascending=False
            )

    results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    return results_df, trained_model_objs, confusion_matrices, feature_importances, scaler


def main():
    print("================================================================")
    print("      CREDIT CARD FRAUD DETECTION - MODEL TRAINING PIPELINE     ")
    print("================================================================")

    # 1. Load and preprocess data
    X, y, label_encoders = load_and_preprocess_data()
    feature_names = X.columns.tolist()

    # 2. Stratified 80/20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"\nTrain Set: {len(X_train):,} samples | Test Set: {len(X_test):,} samples")
    print(f"Train Fraud Rate: {y_train.mean()*100:.2f}% | Test Fraud Rate: {y_test.mean()*100:.2f}%")

    # 3. Train & Evaluate Models
    results_df, trained_models, confusion_matrices, feature_importances, scaler = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, feature_names
    )

    print("\n================================================================")
    print("                   MODEL BENCHMARK RESULTS                     ")
    print("================================================================")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    print(f"\nWinner Model: '{best_model_name}' (F1-Score: {results_df.iloc[0]['F1-Score']:.4f}, PR-AUC: {results_df.iloc[0]['PR-AUC']:.4f})")

    # Save Best Model & Scaler
    joblib.dump(best_model, BASE_DIR / "best_fraud_model.pkl")
    joblib.dump(scaler, BASE_DIR / "scaler.pkl")
    print(f"Saved best model to '{BASE_DIR / 'best_fraud_model.pkl'}'!")

    # --- CHART 1: Model Comparison Bar Chart ---
    plt.figure(figsize=(12, 6))
    metrics_to_plot = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    plot_df = results_df.melt(id_vars=["Model"], value_vars=metrics_to_plot, var_name="Metric", value_name="Score")

    ax = sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", edgecolor="black")
    plt.title("Credit Card Fraud Machine Learning Model Benchmarks", fontsize=14, fontweight="bold", pad=15)
    plt.ylim(0, 1.1)
    plt.ylabel("Performance Score (0.0 - 1.0)", fontsize=11)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.2f}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
                xytext=(0, 3),
                textcoords="offset points",
            )

    plt.tight_layout()
    chart1_path = ARTIFACT_DIR / "model_evaluation_metrics.png"
    plt.savefig(chart1_path, dpi=300)
    plt.close()
    print(f"Saved metric benchmark chart to {chart1_path}")

    # --- CHART 2: Confusion Matrices Grid ---
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, (name, cm) in enumerate(confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            annot_kws={"size": 12, "weight": "bold"},
        )
        axes[idx].set_title(f"{name}\n(TN: {cm[0,0]}, FP: {cm[0,1]}, FN: {cm[1,0]}, TP: {cm[1,1]})", fontweight="bold")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("Actual Label")
        axes[idx].set_xticklabels(["Genuine (0)", "Fraud (1)"])
        axes[idx].set_yticklabels(["Genuine (0)", "Fraud (1)"])

    plt.tight_layout()
    chart2_path = ARTIFACT_DIR / "model_confusion_matrices.png"
    plt.savefig(chart2_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrices grid to {chart2_path}")

    # --- CHART 3: Best Model Feature Importance ---
    if best_model_name in feature_importances:
        top_feat = feature_importances[best_model_name].head(20)[::-1]
        plt.figure(figsize=(10, 7))
        plt.barh(top_feat.index, top_feat.values, color="#2c3e50", edgecolor="black", alpha=0.85)
        plt.title(f"Top 20 Features in Winner Model ({best_model_name})", fontsize=14, fontweight="bold", pad=15)
        plt.xlabel("Feature Importance Score", fontsize=11)
        plt.tight_layout()
        chart3_path = ARTIFACT_DIR / "best_model_feature_importance.png"
        plt.savefig(chart3_path, dpi=300)
        plt.close()
        print(f"Saved feature importance chart to {chart3_path}")

    # 4. Export Benchmark Table to Markdown Report
    report_md = f"""# Machine Learning Model Benchmark & Evaluation Report

> **Dataset**: `model_training_dataset.csv` (50,000 total samples: 40,000 Train / 10,000 Test)  
> **Evaluation Metric**: Stratified 80/20 Test Set (10,000 transactions, 825 Fraud cases)

---

## 1. Executive Model Benchmark Table

| Model Rank | Machine Learning Model | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | PR-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for idx, row in results_df.iterrows():
        report_md += f"| **{idx+1}** | **{row['Model']}** | {row['Accuracy']:.4f} | {row['Precision']:.4f} | {row['Recall']:.4f} | **{row['F1-Score']:.4f}** | {row['ROC-AUC']:.4f} | **{row['PR-AUC']:.4f}** |\n"

    report_md += f"""

---

## 2. Visual Performance Comparison Charts

### A. Performance Metrics Across Models
![Model Evaluation Metrics](C:/Users/prass/.gemini/antigravity-ide/brain/29eef724-1513-490a-9b9c-50e5de9ab179/model_evaluation_metrics.png)

---

### B. Confusion Matrix Comparisons (10,000 Test Set)
![Confusion Matrices Grid](C:/Users/prass/.gemini/antigravity-ide/brain/29eef724-1513-490a-9b9c-50e5de9ab179/model_confusion_matrices.png)

---

### C. Winner Model ({best_model_name}) Feature Importance
![Best Model Feature Importance](C:/Users/prass/.gemini/antigravity-ide/brain/29eef724-1513-490a-9b9c-50e5de9ab179/best_model_feature_importance.png)

---

## 3. Winner Model Summary & Recommendations

* **Winner Algorithm**: **{best_model_name}**
* **F1-Score**: **{results_df.iloc[0]['F1-Score']:.4f}**
* **PR-AUC**: **{results_df.iloc[0]['PR-AUC']:.4f}**
* **Model Artifacts Saved**: `best_fraud_model.pkl`, `feature_encoders.pkl`, `scaler.pkl`
"""

    report_path = ARTIFACT_DIR / "model_benchmark_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"Saved complete benchmark report to {report_path}")
    print("================================================================\n")


if __name__ == "__main__":
    main()
