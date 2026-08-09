import json
from math import radians, sin, cos, sqrt, atan2

# Load city data once
with open("city_master.json", "r", encoding="utf-8") as file:
    CITY_MASTER = json.load(file)

# Case-insensitive lookup
CITY_LOOKUP = {city.lower(): city for city in CITY_MASTER}


def get_city(city: str) -> dict:
    """
    Returns city information from city_master.json.
    Case-insensitive.
    """

    city = city.strip().lower()

    if city not in CITY_LOOKUP:
        raise ValueError(f"City '{city}' not found.")

    return CITY_MASTER[CITY_LOOKUP[city]]
  
def get_country(city: str) -> str:
    return get_city(city)["country"]


def get_currency(city: str) -> str:
    return get_city(city)["currency"]


def get_timezone(city: str) -> str:
    return get_city(city)["timezone"]


def is_currency_mismatch(city: str, currency: str) -> bool:
    return get_currency(city).upper() != currency.upper()


def calculate_distance(city1: str, city2: str) -> float:
    """
    Calculates the great-circle distance between two cities.

    Args:
        city1: Name of first city.
        city2: Name of second city.

    Returns:
        Distance in kilometers.
    """

    city1_data = get_city(city1)
    city2_data = get_city(city2)

    lat1 = radians(city1_data["latitude"])
    lon1 = radians(city1_data["longitude"])

    lat2 = radians(city2_data["latitude"])
    lon2 = radians(city2_data["longitude"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return round(6371 * c, 2)