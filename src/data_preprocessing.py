"""Download and clean the IBM Telco Customer Churn dataset.

This module is intentionally small so that the main cleaning choices are easy
to inspect in the accompanying notebook.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco_churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
EXPECTED_COLUMNS = 21
EXPECTED_ROWS = 7043


def download_raw_data(destination: Path = RAW_DATA_PATH) -> Path:
    """Download the source file once, keeping the original CSV unchanged."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(DATA_URL, destination)
    return destination


def validate_raw_data(data: pd.DataFrame) -> None:
    """Check the basic characteristics expected from the IBM source file."""
    if data.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise ValueError(
            "Unexpected dataset shape. "
            f"Expected {(EXPECTED_ROWS, EXPECTED_COLUMNS)}, received {data.shape}."
        )
    if "Churn" not in data.columns:
        raise ValueError("The downloaded dataset does not contain the Churn target column.")


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load and validate the raw IBM dataset."""
    data = pd.read_csv(path)
    validate_raw_data(data)
    return data


def clean_telco_data(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the small set of data-quality fixes needed for this dataset."""
    cleaned = data.copy()
    cleaned.columns = cleaned.columns.str.strip()

    # TotalCharges is stored as text because a few new customers have blank values.
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    # For customers with zero months of tenure, no charges have accumulated yet.
    zero_tenure_missing_charges = cleaned["TotalCharges"].isna() & cleaned["tenure"].eq(0)
    cleaned.loc[zero_tenure_missing_charges, "TotalCharges"] = 0.0

    if cleaned["TotalCharges"].isna().any():
        raise ValueError("Unexpected missing TotalCharges values remain after cleaning.")

    duplicate_rows = cleaned.duplicated().sum()
    if duplicate_rows:
        cleaned = cleaned.drop_duplicates().copy()

    valid_churn_values = {"Yes", "No"}
    observed_churn_values = set(cleaned["Churn"].dropna().unique())
    if observed_churn_values != valid_churn_values:
        raise ValueError(f"Unexpected Churn values: {observed_churn_values}")

    return cleaned


def save_cleaned_data(data: pd.DataFrame, destination: Path = PROCESSED_DATA_PATH) -> Path:
    """Save the cleaned dataset for later notebooks."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean Telco churn data.")
    parser.add_argument("--download", action="store_true", help="Download the IBM source file.")
    parser.add_argument("--clean", action="store_true", help="Create the cleaned CSV file.")
    args = parser.parse_args()

    if args.download:
        download_raw_data()
        print(f"Downloaded raw data to: {RAW_DATA_PATH}")

    if args.clean:
        raw_data = load_raw_data()
        cleaned_data = clean_telco_data(raw_data)
        save_cleaned_data(cleaned_data)
        print(f"Saved cleaned data to: {PROCESSED_DATA_PATH}")
        print(f"Rows before cleaning: {len(raw_data):,}; rows after cleaning: {len(cleaned_data):,}")


if __name__ == "__main__":
    main()
