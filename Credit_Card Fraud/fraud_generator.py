from __future__ import annotations

from datetime import datetime, timedelta
import random
from typing import Dict, List

# ============================================================
# SPENDING SPIKE
# ============================================================


def spending_spike(
    transaction: Dict,
    amount_ranges: Dict,
) -> Dict:
    """Inject Spending Spike fraud.

    Rules:
    - Increase the transaction amount by 3x–8x.
    - Do not exceed the maximum amount allowed for the merchant category.
    - Mark the transaction as fraud.

    Args:
        transaction: Transaction dictionary.
        amount_ranges: Dictionary containing category-wise amount limits.

    Returns:
        Modified transaction.
    """
    category = transaction["Merchant_Category"]
    _, maximum_amount = amount_ranges[category]

    multiplier = random.uniform(3.0, 8.0)
    new_amount = transaction["Transaction_Amount"] * multiplier

    # Cap at category maximum
    new_amount = min(new_amount, maximum_amount)

    transaction["Transaction_Amount"] = round(new_amount, 2)
    transaction["Fraud_Label"] = 1

    return transaction


# ============================================================
# NEW DEVICE
# ============================================================


def new_device(
    transaction: Dict,
    customer: Dict,
) -> Dict:
    """Inject New Device fraud.

    Rules:
    - Replace the current device with an unknown device.
    - The new device must not be one of the customer's trusted devices.
    - Mark the transaction as fraud.

    Args:
        transaction: Transaction dictionary.
        customer: Customer dictionary.

    Returns:
        Modified transaction.
    """
    trusted_devices = set(customer["trusted_devices"])

    while True:
        device_id = f"DEV{random.randint(100000, 999999)}"
        if device_id not in trusted_devices:
            break

    transaction["Device_ID"] = device_id
    transaction["Fraud_Label"] = 1

    return transaction


# ============================================================
# IMPOSSIBLE TRAVEL
# ============================================================


def impossible_travel(
    transaction: Dict,
    previous_transaction: Dict,
    city_master: Dict,
) -> Dict:
    """Inject Impossible Travel fraud.

    Rules:
    - Choose a city in a different country.
    - Keep timestamp only 5–30 minutes after previous transaction.
    - Update currency.
    - Mark transaction as fraud.
    """
    previous_city = previous_transaction["Location"]
    previous_country = city_master[previous_city]["country"]

    # Select cities from a different country
    candidate_cities = [
        city
        for city, details in city_master.items()
        if details["country"] != previous_country
    ]

    new_city = random.choice(candidate_cities)

    transaction["Location"] = new_city
    transaction["Currency"] = city_master[new_city]["currency"]

    # Keep timestamp unrealistically close
    transaction["Timestamp"] = previous_transaction[
        "Timestamp"
    ] + timedelta(minutes=random.randint(5, 30))

    transaction["Fraud_Label"] = 1

    return transaction


# ============================================================
# MERCHANT BURST
# ============================================================


def merchant_burst(
    transaction: Dict,
    customer: Dict,
    city_master: Dict,
    merchant_master: Dict,
) -> Dict:
    """Inject Merchant Burst fraud.

    Rules:
    - Select a merchant from the same country.
    - Prefer merchants not in the customer's preferred merchants.
    - Update merchant and merchant category.
    - Mark transaction as fraud.

    Note:
    Timestamp modifications should be handled separately
    inside inject_fraud().
    """
    country = city_master[transaction["Location"]]["country"]
    preferred_merchants = set(customer["preferred_merchants"])

    # Merchants not normally used by the customer
    candidate_merchants = [
        merchant
        for merchant in merchant_master[country]
        if merchant not in preferred_merchants
    ]

    # Fallback if every merchant is preferred
    if not candidate_merchants:
        candidate_merchants = list(merchant_master[country].keys())

    merchant = random.choice(candidate_merchants)

    transaction["Merchant"] = merchant
    transaction["Merchant_Category"] = merchant_master[country][merchant][
        "category"
    ]
    transaction["Fraud_Label"] = 1

    return transaction


def apply_merchant_burst(
    transactions: List[Dict],
    start_index: int,
    customer: Dict,
    city_master: Dict,
    merchant_master: Dict,
) -> None:
    """Apply Merchant Burst fraud to multiple consecutive transactions.

    Rules:
    - Modify 3–6 consecutive transactions.
    - Keep them within 1–5 minutes.
    - Use different merchants.
    - Mark all as fraud.
    """
    burst_size = random.randint(3, 6)
    previous_time = transactions[start_index]["Timestamp"]

    for i in range(burst_size):
        index = start_index + i

        if index >= len(transactions):
            break

        transaction = transactions[index]

        if transaction["Customer_ID"] != transactions[start_index]["Customer_ID"]:
            break

        transaction = merchant_burst(
            transaction,
            customer,
            city_master,
            merchant_master,
        )

        previous_time += timedelta(minutes=random.randint(1, 5))
        transaction["Timestamp"] = previous_time
        transaction["Fraud_Label"] = 1


# ============================================================
# HIGH RISK MERCHANT
# ============================================================


def build_high_risk_merchants(merchant_master: Dict) -> list:
    """Build a list of all high-risk merchants.

    Returns:
        [
            {
                "merchant": "...",
                "category": "...",
                "country": "..."
            },
            ...
        ]
    """
    high_risk_merchants = []

    for country, merchants in merchant_master.items():
        for merchant, details in merchants.items():
            if details["risk"] == "High":
                high_risk_merchants.append(
                    {
                        "merchant": merchant,
                        "category": details["category"],
                        "country": country,
                    }
                )

    return high_risk_merchants


def merchant_risk(
    transaction: Dict,
    merchant_master: Dict,
    amount_ranges: Dict,
) -> Dict:
    """Replace the current merchant with a high-risk merchant.

    High-risk categories include:
    - Cryptocurrency
    - Luxury Jewelry
    - Luxury Goods
    - Money Transfer
    - Online Gambling
    - Auction House
    - Gaming
    """
    # Collect all high-risk merchants
    high_risk_merchants = []

    for country, merchants in merchant_master.items():
        for merchant, details in merchants.items():
            if details["risk"] == "High":
                high_risk_merchants.append((merchant, details["category"]))

    # Select one randomly
    merchant, category = random.choice(high_risk_merchants)

    transaction["Merchant"] = merchant
    transaction["Merchant_Category"] = category

    # Generate a realistic amount for that category
    minimum, maximum = amount_ranges[category]

    transaction["Transaction_Amount"] = round(
        random.triangular(
            minimum,
            maximum,
            minimum,
        ),
        2,
    )

    transaction["Fraud_Label"] = 1

    return transaction


# ============================================================
# VELOCITY FRAUD
# ============================================================


def velocity_fraud(
    transactions: List[Dict],
    customer: Dict,
) -> List[Dict]:
    """Create a velocity fraud by making multiple transactions occur within a
    few minutes."""
    if len(transactions) < 3:
        return transactions

    burst_size = min(random.randint(3, 7), len(transactions))
    start_index = random.randint(0, len(transactions) - burst_size)
    base_time = transactions[start_index]["Timestamp"]

    for i in range(burst_size):
        transactions[start_index + i]["Timestamp"] = base_time + timedelta(
            minutes=random.randint(1, 5) * i
        )
        transactions[start_index + i]["Fraud_Label"] = 1

    return transactions


# ============================================================
# VPN FRAUD
# ============================================================


def vpn_fraud(
    transaction: Dict,
) -> Dict:
    """Turn VPN on."""
    transaction["VPN"] = 1
    transaction["Fraud_Label"] = 1

    return transaction


# ============================================================
# FAILED AUTHENTICATION
# ============================================================


def failed_authentication(
    transaction: Dict,
) -> Dict:
    """Simulate multiple login and OTP failures."""
    transaction["Login_Fail_Count"] = random.randint(3, 5)
    transaction["OTP_Fail_Count"] = random.randint(2, 5)
    transaction["Fraud_Label"] = 1

    return transaction


# ============================================================
# COMBINED FRAUD
# ============================================================


def combined_signals(
    transaction: Dict,
    customer: Dict,
    city_master: Dict,
    merchant_master: Dict,
    amount_ranges: Dict,
) -> Dict:
    """Apply multiple fraud indicators to one transaction."""
    # Unknown device
    transaction = new_device(
        transaction,
        customer,
    )

    # VPN enabled
    transaction = vpn_fraud(
        transaction,
    )

    # High-risk merchant
    transaction = merchant_risk(
        transaction,
        merchant_master,
        amount_ranges,
    )

    # Spending spike
    transaction = spending_spike(
        transaction,
        amount_ranges,
    )

    # Authentication failures
    transaction = failed_authentication(
        transaction,
    )

    transaction["Fraud_Label"] = 1

    return transaction


# ============================================================
# FRAUD CONTROLLER
# ============================================================


def inject_fraud(
    transactions: List[Dict],
    customer_master: Dict,
    city_master: Dict,
    merchant_master: Dict,
    amount_ranges: Dict,
) -> List[Dict]:
    """Inject fraud into approximately 4% of transactions.

    Distribution:
    - 20% Spending Spike
    - 20% Velocity Fraud
    - 15% New Device
    - 10% Impossible Travel
    - 10% Merchant Burst
    - 10% Merchant Risk
    - 5% VPN
    - 5% Failed Authentication
    - 5% Combined Signals
    """
    TOTAL_FRAUD = int(len(transactions) * 0.04)

    fraud_distribution = {
        "spending_spike": int(TOTAL_FRAUD * 0.20),
        "velocity": int(TOTAL_FRAUD * 0.20),
        "new_device": int(TOTAL_FRAUD * 0.15),
        "impossible_travel": int(TOTAL_FRAUD * 0.10),
        "merchant_burst": int(TOTAL_FRAUD * 0.10),
        "merchant_risk": int(TOTAL_FRAUD * 0.10),
        "vpn": int(TOTAL_FRAUD * 0.05),
        "failed_auth": int(TOTAL_FRAUD * 0.05),
    }

    fraud_distribution["combined"] = TOTAL_FRAUD - sum(
        fraud_distribution.values()
    )

    used_indices = set()

    def get_random_index():
        while True:
            idx = random.randint(1, len(transactions) - 1)
            if idx not in used_indices:
                used_indices.add(idx)
                return idx

    # -------------------------------------------------
    # Spending Spike
    # -------------------------------------------------
    for _ in range(fraud_distribution["spending_spike"]):
        idx = get_random_index()
        spending_spike(
            transactions[idx],
            amount_ranges,
        )

    # -------------------------------------------------
    # Velocity Fraud
    # -------------------------------------------------
    for _ in range(fraud_distribution["velocity"]):
        idx = get_random_index()
        customer = customer_master[transactions[idx]["Customer_ID"]]
        velocity_fraud(
            transactions,
            customer,
        )

    # -------------------------------------------------
    # New Device
    # -------------------------------------------------
    for _ in range(fraud_distribution["new_device"]):
        idx = get_random_index()
        customer = customer_master[transactions[idx]["Customer_ID"]]
        new_device(
            transactions[idx],
            customer,
        )

    # -------------------------------------------------
    # Impossible Travel
    # -------------------------------------------------
    for _ in range(fraud_distribution["impossible_travel"]):
        idx = get_random_index()
        if idx == 0:
            continue
        impossible_travel(
            transactions[idx],
            transactions[idx - 1],
            city_master,
        )

    # -------------------------------------------------
    # Merchant Burst
    # -------------------------------------------------
    for _ in range(fraud_distribution["merchant_burst"]):
        idx = get_random_index()
        customer = customer_master[transactions[idx]["Customer_ID"]]
        apply_merchant_burst(
            transactions,
            idx,
            customer,
            city_master,
            merchant_master,
        )

    # -------------------------------------------------
    # Merchant Risk
    # -------------------------------------------------
    for _ in range(fraud_distribution["merchant_risk"]):
        idx = get_random_index()
        merchant_risk(
            transactions[idx],
            merchant_master,
            amount_ranges,
        )

    # -------------------------------------------------
    # VPN Fraud
    # -------------------------------------------------
    for _ in range(fraud_distribution["vpn"]):
        idx = get_random_index()
        vpn_fraud(transactions[idx])

    # -------------------------------------------------
    # Failed Authentication
    # -------------------------------------------------
    for _ in range(fraud_distribution["failed_auth"]):
        idx = get_random_index()
        failed_authentication(transactions[idx])

    # -------------------------------------------------
    # Combined Signals
    # -------------------------------------------------
    for _ in range(fraud_distribution["combined"]):
        idx = get_random_index()
        customer = customer_master[transactions[idx]["Customer_ID"]]
        combined_signals(
            transactions[idx],
            customer,
            city_master,
            merchant_master,
            amount_ranges,
        )

    return transactions