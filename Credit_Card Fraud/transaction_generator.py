from __future__ import annotations

from datetime import datetime, timedelta
import random
from typing import Dict, Tuple

# ============================================================
# TIMESTAMP
# ============================================================


def generate_timestamp(
    customer: Dict,
    previous_timestamp: datetime | None,
) -> datetime:
    """Generate the next transaction timestamp.

    Rules:
    - Transactions span the last 180 days.
    - Chronological order.
    - 95% within preferred shopping hours.
    - 5% outside preferred shopping hours.
    """
    start_hour = customer["preferred_hours"]["start"]
    end_hour = customer["preferred_hours"]["end"]

    # First transaction
    if previous_timestamp is None:
        timestamp = datetime.now() - timedelta(days=random.randint(0, 179))

    # Subsequent transactions
    else:
        timestamp = previous_timestamp + timedelta(
            hours=random.randint(6, 96), minutes=random.randint(0, 59)
        )

        # Prevent future timestamps
        if timestamp > datetime.now():
            timestamp = datetime.now()

    # Preferred shopping hours (95%)
    if random.random() < 0.95:
        hour = random.randint(start_hour, end_hour)

    # Outside preferred hours (5%)
    else:
        outside_hours = list(range(0, start_hour)) + list(
            range(end_hour + 1, 24)
        )
        hour = random.choice(outside_hours)

    timestamp = timestamp.replace(
        hour=hour,
        minute=random.randint(0, 59),
        second=random.randint(0, 59),
        microsecond=0,
    )

    return timestamp


# ============================================================
# LOCATION
# ============================================================


def generate_location(
    customer: Dict,
    city_master: Dict,
) -> str:
    """Generate transaction location.

    Distribution:
    - 90% Home City
    - 8% Same Country
    - 2% International
    """
    home_city = customer["home_city"]
    home_country = city_master[home_city]["country"]

    # Cities grouped by country
    same_country = [
        city
        for city, data in city_master.items()
        if data["country"] == home_country and city != home_city
    ]

    international = [
        city
        for city, data in city_master.items()
        if data["country"] != home_country
    ]

    probability = random.random()

    # 90% Home City
    if probability < 0.90:
        return home_city

    # 8% Same Country
    elif probability < 0.98:
        if same_country:
            return random.choice(same_country)
        return home_city

    # 2% International
    return random.choice(international)


# ============================================================
# MERCHANT
# ============================================================


def generate_merchant(
    customer: Dict,
    location: str,
    city_master: Dict,
    merchant_master: Dict,
) -> Tuple[str, str]:
    """Generate a merchant.

    Distribution:
        80% Preferred Merchant
        15% Other Merchant (Same Country)
        5% Merchant from Another Country

    Returns:
        (merchant_name, merchant_category)
    """
    country = city_master[location]["country"]
    probability = random.random()

    # -------------------------------
    # 80% Preferred Merchant
    # -------------------------------
    if probability < 0.80:
        merchant = random.choice(customer["preferred_merchants"])

        # Find merchant category
        for merchant_country in merchant_master:
            if merchant in merchant_master[merchant_country]:
                category = merchant_master[merchant_country][merchant][
                    "category"
                ]
                return merchant, category

    # -------------------------------
    # 15% Same Country Merchant
    # -------------------------------
    elif probability < 0.95:
        merchants = list(merchant_master[country].keys())
        merchant = random.choice(merchants)
        category = merchant_master[country][merchant]["category"]
        return merchant, category

    # -------------------------------
    # 5% International Merchant
    # -------------------------------
    countries = [c for c in merchant_master.keys() if c != country]
    random_country = random.choice(countries)
    merchants = list(merchant_master[random_country].keys())
    merchant = random.choice(merchants)
    category = merchant_master[random_country][merchant]["category"]

    return merchant, category


# ============================================================
# AMOUNT
# ============================================================

AMOUNT_RANGES = {
    "Grocery": (100, 8000),
    "Pharmacy": (100, 15000),
    "Fuel": (500, 6000),
    "Food Delivery": (100, 3000),
    "Marketplace": (300, 25000),
    "Electronics": (2000, 200000),
    "Fashion": (500, 50000),
    "Department Store": (500, 75000),
    "Convenience Store": (100, 2000),
    "Transport": (100, 10000),
    "Travel": (1000, 150000),
    "Luxury Jewelry": (25000, 1000000),
    "Luxury Goods": (10000, 500000),
    "Cryptocurrency": (5000, 500000),
    "Money Transfer": (1000, 1000000),
    "International Transfer": (1000, 1000000),
    "Online Gambling": (500, 200000),
    "Auction House": (50000, 2000000),
    "Gaming": (100, 25000),
}


def generate_amount(merchant_category: str) -> float:
    """Generate a realistic transaction amount based on the merchant category.

    Uses a triangular distribution so that lower amounts are more
    frequent while still allowing occasional high-value transactions.

    Args:
        merchant_category (str): Merchant category.

    Returns:
        float: Transaction amount.
    """
    if merchant_category not in AMOUNT_RANGES:
        raise ValueError(f"Unknown merchant category: {merchant_category}")

    minimum, maximum = AMOUNT_RANGES[merchant_category]
    amount = random.triangular(low=minimum, high=maximum, mode=minimum)

    return round(amount, 2)


# ============================================================
# CURRENCY & SECURITY FEATURES
# ============================================================


def generate_currency(
    location: str,
    city_master: Dict,
) -> str:
    """Generate transaction currency.

    Distribution:
        98% Correct Currency
        2% Currency Mismatch
    """
    expected_currency = city_master[location]["currency"]

    # 98% Correct Currency
    if random.random() < 0.98:
        return expected_currency

    # 2% Currency Mismatch
    all_currencies = {city["currency"] for city in city_master.values()}
    wrong_currencies = list(all_currencies - {expected_currency})

    return random.choice(wrong_currencies)


def generate_device(customer: Dict) -> str:
    """Generate a device ID.

    Distribution:
        95% -> Trusted Device
        5%  -> Unknown Device
    """
    trusted_devices = customer["trusted_devices"]

    if random.random() < 0.95:
        return random.choice(trusted_devices)

    while True:
        new_device = f"DEV{random.randint(100000, 999999)}"
        if new_device not in trusted_devices:
            return new_device


def generate_vpn() -> int:
    """Generate VPN usage for a normal transaction.

    Distribution:
        98% -> No VPN (0)
        2%  -> VPN (1)
    """
    if random.random() < 0.98:
        return 0

    return 1


def generate_login_failures() -> int:
    """Generate login failure count for a normal transaction.

    Distribution:
        92% -> 0
        6%  -> 1
        2%  -> 2–5
    """
    probability = random.random()

    if probability < 0.92:
        return 0
    elif probability < 0.98:
        return 1

    return random.randint(2, 5)


def generate_otp_failures() -> int:
    """Generate OTP failure count for a normal transaction.

    Distribution:
        94% -> 0
        5%  -> 1
        1%  -> 2–5
    """
    probability = random.random()

    if probability < 0.94:
        return 0
    elif probability < 0.99:
        return 1

    return random.randint(2, 5)


# ============================================================
# COMPLETE TRANSACTION
# ============================================================


def create_transaction(
    transaction_id: str,
    customer_id: str,
    customer: Dict,
    previous_timestamp: datetime | None,
    city_master: Dict,
    merchant_master: Dict,
) -> Dict:
    """Generate one complete NORMAL transaction."""
    timestamp = generate_timestamp(customer, previous_timestamp)
    location = generate_location(customer, city_master)
    merchant, merchant_category = generate_merchant(
        customer, location, city_master, merchant_master
    )
    amount = generate_amount(merchant_category)
    currency = generate_currency(location, city_master)
    device = generate_device(customer)
    vpn = generate_vpn()
    login_failures = generate_login_failures()
    otp_failures = generate_otp_failures()

    return {
        "Transaction_ID": transaction_id,
        "Customer_ID": customer_id,
        "Card_Number": customer["card_number"],
        "Transaction_Amount": amount,
        "Merchant": merchant,
        "Merchant_Category": merchant_category,
        "Timestamp": timestamp,
        "Location": location,
        "Currency": currency,
        "Device_ID": device,
        "VPN": vpn,
        "Login_Fail_Count": login_failures,
        "OTP_Fail_Count": otp_failures,
        "Fraud_Label": 0,
    }