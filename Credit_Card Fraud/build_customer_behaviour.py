from __future__ import annotations

import json
from statistics import mean, stdev
import pandas as pd

INPUT_FILE = r"transactions.csv"
OUTPUT_FILE = r"customer_behavior.json"


def build_behavior():

    df = pd.read_csv(INPUT_FILE)

    # Use only genuine transactions
    df = df[df["Fraud_Label"] == 0].copy()

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    df = df.sort_values(
        ["Customer_ID", "Timestamp"]
    )

    customer_behavior = {}

    for customer_id, customer_df in df.groupby("Customer_ID"):

        amounts = customer_df["Transaction_Amount"].tolist()

        weekly_spend = (
            customer_df
            .groupby(customer_df["Timestamp"].dt.isocalendar().week)
            ["Transaction_Amount"]
            .sum()
        )

        monthly_spend = (
            customer_df
            .groupby(customer_df["Timestamp"].dt.month)
            ["Transaction_Amount"]
            .sum()
        )

        weekly_transactions = (
            customer_df
            .groupby(customer_df["Timestamp"].dt.isocalendar().week)
            .size()
        )

        monthly_transactions = (
            customer_df
            .groupby(customer_df["Timestamp"].dt.month)
            .size()
        )

        merchant_frequency = (
            customer_df["Merchant"]
            .value_counts()
            .to_dict()
        )

        category_frequency = (
            customer_df["Merchant_Category"]
            .value_counts()
            .to_dict()
        )

        city_frequency = (
            customer_df["Location"]
            .value_counts()
            .to_dict()
        )

        device_frequency = (
            customer_df["Device_ID"]
            .value_counts()
            .to_dict()
        )

        hour_frequency = (
            customer_df["Timestamp"]
            .dt.hour
            .value_counts()
            .sort_index()
            .to_dict()
        )

        gaps = (
            customer_df["Timestamp"]
            .diff()
            .dropna()
            .dt.total_seconds() / 3600
        )

        customer_behavior[customer_id] = {

            "amount": {
                "mean": round(mean(amounts),2),
                "std": round(stdev(amounts),2) if len(amounts)>1 else 0,
                "min": round(min(amounts),2),
                "max": round(max(amounts),2),
            },

            "weekly_spend": {
                "mean": round(weekly_spend.mean(),2),
                "min": round(weekly_spend.min(),2),
                "max": round(weekly_spend.max(),2),
            },

            "monthly_spend": {
                "mean": round(monthly_spend.mean(),2),
                "min": round(monthly_spend.min(),2),
                "max": round(monthly_spend.max(),2),
            },

            "weekly_transactions": {
                "mean": round(weekly_transactions.mean(),2),
                "min": int(weekly_transactions.min()),
                "max": int(weekly_transactions.max()),
            },

            "monthly_transactions": {
                "mean": round(monthly_transactions.mean(),2),
                "min": int(monthly_transactions.min()),
                "max": int(monthly_transactions.max()),
            },

            "merchant_frequency": merchant_frequency,

            "merchant_category_frequency": category_frequency,

            "city_frequency": city_frequency,

            "device_frequency": device_frequency,

            "hour_frequency": hour_frequency,

            "transaction_gap_hours": {
                "mean": round(gaps.mean(),2) if len(gaps) else 0,
                "min": round(gaps.min(),2) if len(gaps) else 0,
                "max": round(gaps.max(),2) if len(gaps) else 0,
            }

        }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(customer_behavior, f, indent=4)

    print(f"\nCustomer behaviour saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    build_behavior()