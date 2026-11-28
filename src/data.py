"""Data loading utilities.

Supported sources:
  - "california" : California Housing dataset (downloaded via scikit-learn)
  - "synthetic"  : generated dataset (works fully offline)
  - path to a CSV file (must contain the target column)
"""
import numpy as np
import pandas as pd

TARGET = "price"


def make_synthetic(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic-looking house price dataset."""
    rng = np.random.default_rng(seed)
    area = rng.normal(1800, 600, n).clip(450, 5000)
    bedrooms = np.clip((area / 700 + rng.normal(0, 0.8, n)).round(), 1, 7)
    bathrooms = np.clip((bedrooms * 0.6 + rng.normal(0, 0.5, n)).round(), 1, 6)
    age = rng.integers(0, 80, n)
    location_score = rng.uniform(1, 10, n)
    garage = rng.integers(0, 4, n)
    dist_city = rng.uniform(0.5, 40, n)

    price = (
        45_000
        + area * 130
        + bedrooms * 6_000
        + bathrooms * 11_000
        - age * 900
        + location_score * 14_000
        + garage * 8_000
        - dist_city * 2_200
        + (area * location_score) * 6  # interaction effect
        + rng.normal(0, 22_000, n)
    ).clip(40_000)

    return pd.DataFrame(
        {
            "area_sqft": area.round(0),
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "location_score": location_score.round(2),
            "garage_spaces": garage,
            "distance_to_city_km": dist_city.round(1),
            TARGET: price.round(0),
        }
    )


def load_data(source: str = "california") -> pd.DataFrame:
    if source == "synthetic":
        return make_synthetic()
    if source == "california":
        try:
            from sklearn.datasets import fetch_california_housing

            df = fetch_california_housing(as_frame=True).frame
            return df.rename(columns={"MedHouseVal": TARGET})  # unit: $100,000
        except Exception as exc:  # no internet, etc.
            print(f"[warn] Could not load California dataset ({exc}). Using synthetic data.")
            return make_synthetic()
    return pd.read_csv(source)
