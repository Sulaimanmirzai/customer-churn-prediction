"""Build, fit, and save the baseline churn-model pipelines."""

from __future__ import annotations

import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.feature_engineering import create_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42


def build_model_pipelines(
    numeric_columns: list[str], categorical_columns: list[str]
) -> dict[str, Pipeline]:
    """Create the three baseline pipelines used in the project."""
    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(numeric_columns, categorical_columns, scale_numeric=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )

    random_forest_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(numeric_columns, categorical_columns, scale_numeric=False)),
            (
                "classifier",
                RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            ),
        ]
    )

    xgboost_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(numeric_columns, categorical_columns, scale_numeric=False)),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression": logistic_pipeline,
        "Random Forest": random_forest_pipeline,
        "XGBoost": xgboost_pipeline,
    }


def fit_models(models: dict[str, Pipeline], X_train, y_train) -> dict[str, Pipeline]:
    """Fit each pipeline on the same training data."""
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def save_models(models: dict[str, Pipeline], models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Save fitted pipelines, including their preprocessing steps."""
    models_dir.mkdir(parents=True, exist_ok=True)
    filenames = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
    }

    saved_paths = {}
    for model_name, model in models.items():
        path = models_dir / filenames[model_name]
        with path.open("wb") as file:
            pickle.dump(model, file)
        saved_paths[model_name] = path
    return saved_paths


def load_model(path: Path) -> Pipeline:
    """Load a serialized model pipeline."""
    with path.open("rb") as file:
        return pickle.load(file)
