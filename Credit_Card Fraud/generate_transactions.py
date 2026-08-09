"""
Credit Card Fraud Detection - Main Transaction Generator Script
Generates synthetic credit card transactions across 400 customers
with a 4.00% target fraud rate using transaction_generator and fraud_generator.
"""

from datetime import datetime
import json
from pathlib import Path
import random
from typing import Dict, List

import numpy as np
import pandas as pd

from fraud_generator import inject_fraud
from transaction_generator import AMOUNT_RANGES, create_transaction

BASE_DIR = Path(__file__).resolve().parent

CITY_MASTER_PATH = BASE_DIR / "city_master.json"
MERCHANT_MASTER_PATH = BASE_DIR / "merchant_master.json"
CUSTOMER_MASTER_PATH = BASE_DIR / "customer_master.json"
OUTPUT_PATH = BASE_DIR / "transactions.csv"


def load_master_files():
    """Load all 3 master JSON files."""
    with open(CITY_MASTER_PATH, "r", encoding="utf-8") as f:
        city_master = json.load(f)

    with open(MERCHANT_MASTER_PATH, "r", encoding="utf-8") as f:
        merchant_master = json.load(f)

    with open(CUSTOMER_MASTER_PATH, "r", encoding="utf-8") as f:
        customer_master = json.load(f)

    return city_master, merchant_master, customer_master


def main():
    print("================================================================")
    print("   CREDIT CARD FRAUD DETECTION - DATASET GENERATOR")
    print("================================================================")

    # 1. Load Master Data
    print("Loading master JSON files...")
    city_master, merchant_master, customer_master = load_master_files()

    total_target = 50000
    customers = list(customer_master.keys())
    num_customers = len(customers)

    print(f"Target dataset size: {total_target:,} rows across {num_customers} customers")

    # 2. Distribute 50,000 baseline transactions across 400 customers
    np.random.seed(42)
    random.seed(42)

    weights = np.random.dirichlet(np.ones(num_customers) * 2)
    counts = (weights * total_target).astype(int)
    diff = total_target - sum(counts)
    counts[:diff] += 1

    transactions = []
    global_counter = 1

    print("\nGenerating baseline transactions per customer...")
    for idx, c_id in enumerate(customers):
        c_info = customer_master[c_id]
        c_count = counts[idx]

        prev_ts = None
        for _ in range(c_count):
            txn_id = f"TXN{global_counter:06d}"
            txn = create_transaction(
                transaction_id=txn_id,
                customer_id=c_id,
                customer=c_info,
                previous_timestamp=prev_ts,
                city_master=city_master,
                merchant_master=merchant_master,
            )
            prev_ts = txn["Timestamp"]
            transactions.append(txn)
            global_counter += 1

    print(f"Baseline transactions generated: {len(transactions):,}")

    # 3. Inject Fraud Scenarios
    print("\nInjecting synthetic fraud scenarios (~4% target rate)...")
    transactions = inject_fraud(
        transactions=transactions,
        customer_master=customer_master,
        city_master=city_master,
        merchant_master=merchant_master,
        amount_ranges=AMOUNT_RANGES,
    )

    # 4. Convert to DataFrame & Sort Chronologically per Customer
    df = pd.DataFrame(transactions)
    df["Timestamp_dt"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values(by=["Customer_ID", "Timestamp_dt"]).reset_index(drop=True)

    # Format Timestamp to standard string format
    df["Timestamp"] = df["Timestamp_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Re-assign clean sequential Transaction_IDs (TXN000001 to TXN050000)
    df["Transaction_ID"] = [f"TXN{i+1:06d}" for i in range(len(df))]
    df = df.drop(columns=["Timestamp_dt"])

    # Enforce strict column order
    expected_cols = [
        "Transaction_ID",
        "Customer_ID",
        "Card_Number",
        "Transaction_Amount",
        "Merchant",
        "Merchant_Category",
        "Timestamp",
        "Location",
        "Currency",
        "Device_ID",
        "VPN",
        "Login_Fail_Count",
        "OTP_Fail_Count",
        "Fraud_Label",
    ]
    df = df[expected_cols]

    # Save to transactions.csv
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSuccessfully generated and saved '{OUTPUT_PATH.name}'!")

    # 5. Validation Summary Report
    print("\n================================================================")
    print("                    DATASET VALIDATION REPORT                   ")
    print("================================================================")
    print(f"Total Rows:             {len(df):,}")
    print(f"Total Columns:          {len(df.columns)}")
    print(f"Missing Values:         {df.isnull().sum().sum()}")
    print(f"Unique Customers:       {df['Customer_ID'].nunique()} / {num_customers}")
    print(f"Duplicate Txn IDs:      {df['Transaction_ID'].duplicated().sum()}")

    fraud_counts = df["Fraud_Label"].value_counts()
    legit_cnt = fraud_counts.get(0, 0)
    fraud_cnt = fraud_counts.get(1, 0)
    fraud_pct = (fraud_cnt / len(df)) * 100
    print(f"Legitimate (0):         {legit_cnt:,} ({(legit_cnt/len(df))*100:.2f}%)")
    print(f"Fraud (1):              {fraud_cnt:,} ({fraud_pct:.2f}%)")

    min_ts = df["Timestamp"].min()
    max_ts = df["Timestamp"].max()
    print(f"Timestamp Min:          {min_ts}")
    print(f"Timestamp Max:          {max_ts}")
    print("================================================================\n")


if __name__ == "__main__":
    main()
