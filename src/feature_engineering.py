"""Reusable preprocessing helpers for the customer churn models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco_churn.csv"
TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMNS = ["customerID"]
RANDOM_STATE = 42


def load_modeling_data(path: Path = CLEANED_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the cleaned data and return predictors with a binary churn target."""
    data = pd.read_csv(path)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' was not found.")

    target = data[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Churn contains values other than 'Yes' and 'No'.")

    predictors = data.drop(columns=[TARGET_COLUMN, *IDENTIFIER_COLUMNS])
    return predictors, target.astype(int)


def identify_feature_types(predictors: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical model inputs.

    SeniorCitizen is stored as 0/1, but it represents a customer group rather
    than a measured quantity, so it is treated as categorical.
    """
    categorical_columns = predictors.select_dtypes(include=["object", "category"]).columns.tolist()

    if "SeniorCitizen" in predictors.columns:
        categorical_columns.append("SeniorCitizen")

    categorical_columns = list(dict.fromkeys(categorical_columns))
    numeric_columns = [column for column in predictors.columns if column not in categorical_columns]

    return numeric_columns, categorical_columns


def split_data(
    predictors: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible, stratified holdout split."""
    return train_test_split(
        predictors,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def create_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a transformer to fit on training data within a model pipeline.

    Scaling is useful for Logistic Regression. Tree-based models can use the
    same encoding and imputation but do not need scaled numeric variables.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_columns),
            ("categorical", categorical_transformer, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return readable names after a fitted ColumnTransformer."""
    return preprocessor.get_feature_names_out().tolist()
