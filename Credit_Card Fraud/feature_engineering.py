"""
============================================================
Feature Engineering for Credit Card Fraud Detection
============================================================

Input Files
-----------
1. transactions.csv
2. customer_behavior.json
3. customer_master.json
4. city_master.json
5. merchant_master.json

Output
------
feature_engineered_dataset.csv
"""

from helper import calculate_distance
import json
import numpy as np
import pandas as pd

from helper import *


# ============================================================
# Constants
# ============================================================

TRANSACTION_FILE = "transactions.csv"

CUSTOMER_BEHAVIOR_FILE = "customer_behavior.json"

CUSTOMER_MASTER_FILE = "customer_master.json"

CITY_MASTER_FILE = "city_master.json"

MERCHANT_MASTER_FILE = "merchant_master.json"

OUTPUT_FILE = "feature_engineered_dataset.csv"


# ============================================================
# Load Files
# ============================================================

def load_files():
    """
    Load all required CSV and JSON files.

    Returns
    -------
    transactions : pandas.DataFrame
    customer_behavior : dict
    customer_master : dict
    city_master : dict
    merchant_master : dict
    """

    # Load transaction dataset
    transactions = pd.read_csv(TRANSACTION_FILE)

    # Load customer behaviour
    with open(CUSTOMER_BEHAVIOR_FILE, "r", encoding="utf-8") as file:
        customer_behavior = json.load(file)

    # Load customer master
    with open(CUSTOMER_MASTER_FILE, "r", encoding="utf-8") as file:
        customer_master = json.load(file)

    # Load city master
    with open(CITY_MASTER_FILE, "r", encoding="utf-8") as file:
        city_master = json.load(file)

    # Load merchant master
    with open(MERCHANT_MASTER_FILE, "r", encoding="utf-8") as file:
        merchant_master = json.load(file)

    print("All files loaded successfully.")

    return (
        transactions,
        customer_behavior,
        customer_master,
        city_master,
        merchant_master,
    )


# ============================================================
# Preprocessing
# ============================================================

def preprocess(df):
    """
    Preprocess transaction dataset.

    Steps
    -----
    1. Convert Timestamp to datetime.
    2. Sort by Customer_ID and Timestamp.
    3. Reset index.
    """

    # Convert Timestamp column
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    # Sort transactions customer-wise
    df = df.sort_values(
        by=["Customer_ID", "Timestamp"]
    )

    # Reset index
    df.reset_index(drop=True, inplace=True)

    print("Preprocessing completed.")

    return df


def add_amount_features(
    df,
    customer_behavior,
):
    """
    Create

    Amount_Deviation

    Amount_Zscore

    Weekly_Spend

    Weekly_Spend_Ratio

    Monthly_Spend

    Monthly_Spend_Ratio
    """

    # New columns
    df["Amount_Deviation"] = 0.0
    df["Amount_Zscore"] = 0.0

    df["Weekly_Spend"] = 0.0
    df["Weekly_Spend_Ratio"] = 0.0

    df["Monthly_Spend"] = 0.0
    df["Monthly_Spend_Ratio"] = 0.0

    # Process customer-wise
    for customer_id, customer_df in df.groupby("Customer_ID"):

        behavior = customer_behavior[customer_id]

        amount_mean = behavior["amount"]["mean"]
        amount_std = behavior["amount"]["std"]

        weekly_mean = behavior["weekly_spend"]["mean"]
        monthly_mean = behavior["monthly_spend"]["mean"]

        # Running totals
        weekly_spend = {}
        monthly_spend = {}

        for idx, row in customer_df.iterrows():

            amount = row["Transaction_Amount"]

            # -----------------------------
            # Amount Features
            # -----------------------------

            df.at[idx, "Amount_Deviation"] = (
                amount - amount_mean
            )

            if amount_std > 0:

                df.at[idx, "Amount_Zscore"] = (
                    amount - amount_mean
                ) / amount_std

            else:

                df.at[idx, "Amount_Zscore"] = 0

            # -----------------------------
            # Weekly Spend
            # -----------------------------

            week = row["Timestamp"].isocalendar().week

            if week not in weekly_spend:
                weekly_spend[week] = 0

            weekly_spend[week] += amount

            df.at[idx, "Weekly_Spend"] = weekly_spend[week]

            if weekly_mean > 0:

                df.at[idx, "Weekly_Spend_Ratio"] = (
                    weekly_spend[week] / weekly_mean
                )

            # -----------------------------
            # Monthly Spend
            # -----------------------------

            month = row["Timestamp"].month

            if month not in monthly_spend:
                monthly_spend[month] = 0

            monthly_spend[month] += amount

            df.at[idx, "Monthly_Spend"] = monthly_spend[month]

            if monthly_mean > 0:

                df.at[idx, "Monthly_Spend_Ratio"] = (
                    monthly_spend[month] / monthly_mean
                )

    print("Amount features created.")

    return df


# ============================================================
# ============================================================
# Velocity Features
# ============================================================

def add_velocity_features(df):
    """
    Create

    Previous_Timestamp

    Time_Since_Previous_Hours

    Transactions_Last_Hour

    Transactions_Last_Day

    Transactions_Last_Week

    Transactions_Last_Month

    Weekly_Transaction_Ratio

    Monthly_Transaction_Ratio
    """

    # Initialize columns
    df["Previous_Timestamp"] = pd.NaT

    df["Time_Since_Previous_Hours"] = np.nan

    df["Transactions_Last_Hour"] = 0

    df["Transactions_Last_Day"] = 0

    df["Transactions_Last_Week"] = 0

    df["Transactions_Last_Month"] = 0

    df["Weekly_Transaction_Ratio"] = 0.0

    df["Monthly_Transaction_Ratio"] = 0.0

    # Process each customer separately
    for customer_id, customer_df in df.groupby("Customer_ID"):

        indices = customer_df.index.tolist()

        timestamps = customer_df["Timestamp"].tolist()

        for i in range(len(indices)):

            current_index = indices[i]

            current_time = timestamps[i]

            # -----------------------------------
            # Previous Timestamp
            # -----------------------------------

            if i == 0:

                df.at[current_index, "Previous_Timestamp"] = pd.NaT

                df.at[current_index, "Time_Since_Previous_Hours"] = np.nan

            else:

                previous_time = timestamps[i - 1]

                df.at[current_index, "Previous_Timestamp"] = previous_time

                diff = (
                    current_time - previous_time
                ).total_seconds() / 3600

                df.at[current_index, "Time_Since_Previous_Hours"] = round(diff, 2)

            # -----------------------------------
            # Rolling Counts
            # -----------------------------------

            hour_count = 0
            day_count = 0
            week_count = 0
            month_count = 0

            for j in range(i):

                delta_hours = (
                    current_time - timestamps[j]
                ).total_seconds() / 3600

                if delta_hours <= 1:
                    hour_count += 1

                if delta_hours <= 24:
                    day_count += 1

                if delta_hours <= 24 * 7:
                    week_count += 1

                if delta_hours <= 24 * 30:
                    month_count += 1

            df.at[current_index, "Transactions_Last_Hour"] = hour_count

            df.at[current_index, "Transactions_Last_Day"] = day_count

            df.at[current_index, "Transactions_Last_Week"] = week_count

            df.at[current_index, "Transactions_Last_Month"] = month_count

            # -----------------------------------
            # Ratios
            # -----------------------------------

            elapsed_days = max(
                (
                    current_time - timestamps[0]
                ).days,
                1,
            )

            avg_week = (i + 1) / max(elapsed_days / 7, 1)

            avg_month = (i + 1) / max(elapsed_days / 30, 1)

            df.at[current_index, "Weekly_Transaction_Ratio"] = round(
                week_count / avg_week,
                2,
            )

            df.at[current_index, "Monthly_Transaction_Ratio"] = round(
                month_count / avg_month,
                2,
            )

    print("Velocity features created.")

    return df



# ============================================================
# Location Features
# ============================================================

def add_location_features(
    df,
    city_master,
    customer_master,
):
    """
    Create

    Previous_Location

    Distance_From_Previous

    Travel_Time_Hours

    Travel_Speed

    Home_City_Flag

    Foreign_Transaction_Flag

    Currency_Mismatch_Flag
    """

    # Initialize columns
    df["Previous_Location"] = np.nan

    df["Distance_From_Previous"] = 0.0

    df["Travel_Time_Hours"] = np.nan

    df["Travel_Speed"] = 0.0

    df["Home_City_Flag"] = 0

    df["Foreign_Transaction_Flag"] = 0

    df["Currency_Mismatch_Flag"] = 0

    # Process customer-wise
    for customer_id, customer_df in df.groupby("Customer_ID"):

        indices = customer_df.index.tolist()

        home_city = customer_master[customer_id]["home_city"]

        home_country = city_master[home_city]["country"]

        for i in range(len(indices)):

            idx = indices[i]

            current_city = df.at[idx, "Location"]

            current_country = city_master[current_city]["country"]

            current_currency = city_master[current_city]["currency"]

            # -----------------------------------------
            # Home City
            # -----------------------------------------

            df.at[idx, "Home_City_Flag"] = int(
                current_city == home_city
            )

            # -----------------------------------------
            # Foreign Transaction
            # -----------------------------------------

            df.at[idx, "Foreign_Transaction_Flag"] = int(
                current_country != home_country
            )

            # -----------------------------------------
            # Currency Mismatch
            # -----------------------------------------

            df.at[idx, "Currency_Mismatch_Flag"] = int(
                df.at[idx, "Currency"] != current_currency
            )

            # -----------------------------------------
            # First Transaction
            # -----------------------------------------

            if i == 0:
                continue

            previous_idx = indices[i - 1]

            previous_city = df.at[previous_idx, "Location"]

            previous_time = df.at[previous_idx, "Timestamp"]

            current_time = df.at[idx, "Timestamp"]

            df.at[idx, "Previous_Location"] = previous_city

            # -----------------------------------------
            # Distance
            # -----------------------------------------

            distance = calculate_distance(
                previous_city,
                current_city,
            )

            df.at[idx, "Distance_From_Previous"] = round(
                distance,
                2,
            )

            # -----------------------------------------
            # Travel Time
            # -----------------------------------------

            hours = (
                current_time - previous_time
            ).total_seconds() / 3600

            df.at[idx, "Travel_Time_Hours"] = round(
                hours,
                2,
            )

            # -----------------------------------------
            # Travel Speed
            # -----------------------------------------

            if hours > 0:

                df.at[idx, "Travel_Speed"] = round(
                    distance / hours,
                    2,
                )

    print("Location features created.")

    return df


# ============================================================
## ============================================================
# Merchant Features
# ============================================================

def add_merchant_features(
    df,
    customer_behavior,
    merchant_master,
):
    """
    Create

    Preferred_Merchant_Flag

    Merchant_Frequency

    Merchant_Risk

    Preferred_Category_Flag
    """

    # Initialize columns
    df["Preferred_Merchant_Flag"] = 0
    df["Merchant_Frequency"] = 0
    df["Merchant_Risk"] = 0
    df["Preferred_Category_Flag"] = 0

    # Risk Mapping
    risk_mapping = {
        "Low": 0,
        "Moderate": 1,
        "High": 2,
    }

    # Process each transaction
    for idx, row in df.iterrows():

        customer_id = row["Customer_ID"]

        merchant = row["Merchant"]

        category = row["Merchant_Category"]

        behaviour = customer_behavior[customer_id]

        merchant_frequency = behaviour["merchant_frequency"]

        category_frequency = behaviour["merchant_category_frequency"]

        # ---------------------------------------
        # Preferred Merchant Flag
        # ---------------------------------------

        if merchant in merchant_frequency:
            df.at[idx, "Preferred_Merchant_Flag"] = 1

            df.at[idx, "Merchant_Frequency"] = (
                merchant_frequency[merchant]
            )

        # ---------------------------------------
        # Preferred Category Flag
        # ---------------------------------------

        if category in category_frequency:
            df.at[idx, "Preferred_Category_Flag"] = 1

        # ---------------------------------------
        # Merchant Risk
        # ---------------------------------------

        risk = 0

        found = False

        for country in merchant_master:

            if merchant in merchant_master[country]:

                risk = risk_mapping[
                    merchant_master[country][merchant]["risk"]
                ]

                found = True

                break

        df.at[idx, "Merchant_Risk"] = risk

    print("Merchant features created.")

    return df


## ============================================================
# Device Features
# ============================================================

def add_device_features(
    df,
    customer_behavior,
):
    """
    Create

    Trusted_Device_Flag

    Device_Frequency

    Primary_Device_Flag
    """

    # Initialize columns
    df["Trusted_Device_Flag"] = 0
    df["Device_Frequency"] = 0
    df["Primary_Device_Flag"] = 0

    for idx, row in df.iterrows():

        customer_id = row["Customer_ID"]
        device = row["Device_ID"]

        behaviour = customer_behavior[customer_id]

        device_frequency = behaviour["device_frequency"]

        # ---------------------------------------
        # Trusted Device
        # ---------------------------------------

        if device in device_frequency:

            df.at[idx, "Trusted_Device_Flag"] = 1

            frequency = device_frequency[device]

            df.at[idx, "Device_Frequency"] = frequency

            # ---------------------------------------
            # Primary Device
            # ---------------------------------------

            primary_device = max(
                device_frequency,
                key=device_frequency.get,
            )

            if device == primary_device:

                df.at[idx, "Primary_Device_Flag"] = 1

    print("Device features created.")

    return df


# ============================================================
# ============================================================
# Time Features
# ============================================================

def add_time_features(df):
    """
    Create

    Hour

    Day_Of_Week

    Week

    Month

    Is_Weekend

    Off_Peak_Hour

    Night_Transaction
    """

    # -----------------------------------
    # Basic Time Features
    # -----------------------------------

    df["Hour"] = df["Timestamp"].dt.hour

    df["Day_Of_Week"] = df["Timestamp"].dt.dayofweek
    # Monday = 0 .... Sunday = 6

    df["Week"] = (
        df["Timestamp"]
        .dt.isocalendar()
        .week
        .astype(int)
    )

    df["Month"] = df["Timestamp"].dt.month

    # -----------------------------------
    # Weekend
    # Saturday = 5
    # Sunday = 6
    # -----------------------------------

    df["Is_Weekend"] = (
        df["Day_Of_Week"] >= 5
    ).astype(int)

    # -----------------------------------
    # Off Peak Hours
    #
    # Peak Hours
    # 08:00 - 22:00
    #
    # Off Peak
    # 22:00 - 08:00
    # -----------------------------------

    df["Off_Peak_Hour"] = (
        (df["Hour"] < 8) |
        (df["Hour"] >= 22)
    ).astype(int)

    # -----------------------------------
    # Night Transaction
    #
    # 00:00 - 05:59
    # -----------------------------------

    df["Night_Transaction"] = (
        (df["Hour"] >= 0) &
        (df["Hour"] < 6)
    ).astype(int)

    print("Time features created.")

    return df


# ============================================================
# Authentication Features
# ============================================================

def add_authentication_features(df):
    """
    Create

    Total_Failures

    Authentication_Risk
    """

    # -----------------------------------
    # Total Authentication Failures
    # -----------------------------------

    df["Total_Failures"] = (
        df["Login_Fail_Count"] +
        df["OTP_Fail_Count"]
    )

    # -----------------------------------
    # Authentication Risk Score
    #
    # 0 -> No failures
    # 1 -> Low
    # 2 -> Medium
    # 3 -> High
    # -----------------------------------

    def calculate_authentication_risk(row):

        total = row["Total_Failures"]

        if total == 0:
            return 0

        elif total <= 2:
            return 1

        elif total <= 4:
            return 2

        else:
            return 3

    df["Authentication_Risk"] = df.apply(
        calculate_authentication_risk,
        axis=1,
    )

    print("Authentication features created.")

    return df


# ============================================================
# Account Features
# ============================================================

def add_account_features(
    df,
    customer_master,
):
    """
    Create

    Account_Age_Days
    """

    # Initialize column
    df["Account_Age_Days"] = 0

    # Populate account age for each transaction
    for idx, row in df.iterrows():

        customer_id = row["Customer_ID"]

        df.at[idx, "Account_Age_Days"] = (
            customer_master[customer_id]["account_age_days"]
        )

    print("Account features created.")

    return df


# ============================================================
# Validation
# ============================================================

def validate_dataset(df):
    """
    Validate

    Missing Values

    Duplicate Transaction IDs

    Infinite Values

    Duplicate Rows
    """

    print("\nValidating feature engineered dataset...")

    # ---------------------------------------
    # Missing Values
    # ---------------------------------------

    missing_values = df.isnull().sum()

    if missing_values.sum() == 0:
        print("[OK] No missing values found.")
    else:
        print("\nMissing Values:")
        print(missing_values[missing_values > 0])

    # ---------------------------------------
    # Infinite Values
    # ---------------------------------------

    numeric_columns = df.select_dtypes(include=[np.number]).columns

    infinite_values = np.isinf(df[numeric_columns]).sum().sum()

    if infinite_values == 0:
        print("[OK] No infinite values found.")
    else:
        print(f"[FAIL] Infinite values found: {infinite_values}")

    # ---------------------------------------
    # Duplicate Transaction IDs
    # ---------------------------------------

    duplicate_ids = df["Transaction_ID"].duplicated().sum()

    if duplicate_ids == 0:
        print("[OK] Transaction IDs are unique.")
    else:
        print(f"[FAIL] Duplicate Transaction IDs: {duplicate_ids}")

    # ---------------------------------------
    # Duplicate Rows
    # ---------------------------------------

    duplicate_rows = df.duplicated().sum()

    if duplicate_rows == 0:
        print("[OK] No duplicate rows found.")
    else:
        print(f"[FAIL] Duplicate rows: {duplicate_rows}")

    # ---------------------------------------
    # Dataset Shape
    # ---------------------------------------

    print("\nDataset Summary")

    print(f"Rows    : {len(df)}")
    print(f"Columns : {len(df.columns)}")

    print("\nValidation completed.\n")


# ============================================================
# Save Dataset
# ============================================================

def save_dataset(df):
    """
    Save feature engineered dataset.
    """

def save_dataset(df):

    df = df.sort_values(
        ["Customer_ID", "Timestamp"]
    ).reset_index(drop=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(f"\nFeature engineered dataset saved successfully.")
    print(f"Output File : {OUTPUT_FILE}")


# ============================================================
# Main
# ============================================================

def main():

    (
        transactions,
        customer_behavior,
        customer_master,
        city_master,
        merchant_master,
    ) = load_files()

    transactions = preprocess(transactions)

    transactions = add_amount_features(
        transactions,
        customer_behavior,
    )

    transactions = add_velocity_features(
        transactions,
    )

    transactions = add_location_features(
        transactions,
        city_master,
        customer_master,
    )

    transactions = add_merchant_features(
        transactions,
        customer_behavior,
        merchant_master,
    )

    transactions = add_device_features(
        transactions,
        customer_behavior,
    )

    transactions = add_time_features(
        transactions,
    )

    transactions = add_authentication_features(
        transactions,
    )

    transactions = add_account_features(
        transactions,
        customer_master,
    )

    validate_dataset(transactions)

    save_dataset(transactions)


if __name__ == "__main__":
    main()