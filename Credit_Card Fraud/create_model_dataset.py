"""
Create Model Training Dataset Script
Creates a new dedicated CSV file 'model_training_dataset.csv' for Machine Learning training.
Drops the 8 redundant features (correlation > 0.95) identified during EDA while keeping 'feature_engineered_dataset.csv' completely untouched.
"""

import os
from pathlib import Path
import pandas as pd

INPUT_FILE = "feature_engineered_dataset.csv"
OUTPUT_FILE = "model_training_dataset.csv"

# Redundant features identified during EDA (Pearson r > 0.95)
REDUNDANT_FEATURES = [
    "Amount_Deviation",
    "Monthly_Spend",
    "Monthly_Spend_Ratio",
    "Transactions_Last_Week",
    "Transactions_Last_Month",
    "Monthly_Transaction_Ratio",
    "Travel_Time_Hours",
    "Month",
]


def create_model_dataset():
    print("================================================================")
    print("      CREATING MODEL TRAINING DATASET (model_training_dataset.csv) ")
    print("================================================================")

    # 1. Load original feature engineered dataset
    print(f"Loading '{INPUT_FILE}'...")
    df_original = pd.read_csv(INPUT_FILE)
    print(f"Original Dataset Shape: {df_original.shape[0]:,} rows, {df_original.shape[1]} columns")

    # Create a copy for model dataset
    df_model = df_original.copy()

    # 2. Drop the 8 redundant features
    print(f"\nDropping 8 redundant features (Correlation > 0.95):")
    for feat in REDUNDANT_FEATURES:
        print(f" - Dropping: {feat}")

    df_model = df_model.drop(columns=REDUNDANT_FEATURES)

    # 3. Clean baseline NaNs (400 initial transactions per customer)
    # Fill numeric time deltas with -1 or fallback marker
    if "Time_Since_Previous_Hours" in df_model.columns:
        df_model["Time_Since_Previous_Hours"] = df_model["Time_Since_Previous_Hours"].fillna(-1.0)

    if "Previous_Location" in df_model.columns:
        df_model["Previous_Location"] = df_model["Previous_Location"].fillna("UNKNOWN")

    if "Previous_Timestamp" in df_model.columns:
        df_model["Previous_Timestamp"] = df_model["Previous_Timestamp"].fillna("UNKNOWN")

    # 4. Validate output dataset
    print(f"\n================================================================")
    print("                 MODEL DATASET SUMMARY REPORT                  ")
    print("================================================================")
    print(f"Original Dataset ('{INPUT_FILE}') Columns:  {df_original.shape[1]}")
    print(f"Model Dataset ('{OUTPUT_FILE}') Columns:     {df_model.shape[1]}")
    print(f"Total Rows:                                   {len(df_model):,}")
    print(f"Total Missing / Null Values Remaining:        {df_model.isnull().sum().sum()}")
    print(f"Fraud Rows (1):                               {df_model['Fraud_Label'].sum():,} ({(df_model['Fraud_Label'].mean()*100):.2f}%)")
    print("================================================================")

    # 5. Save to model_training_dataset.csv
    df_model.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSuccessfully saved model training dataset to '{OUTPUT_FILE}'!")


if __name__ == "__main__":
    create_model_dataset()
