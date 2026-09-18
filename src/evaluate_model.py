"""Evaluation and interpretation helpers for the churn-model baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_classifier(model, X_test, y_test) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate one fitted classifier using the default 0.5 decision threshold."""
    predicted_labels = model.predict(X_test)
    predicted_probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predicted_labels),
        "Precision": precision_score(y_test, predicted_labels, zero_division=0),
        "Recall": recall_score(y_test, predicted_labels, zero_division=0),
        "F1 Score": f1_score(y_test, predicted_labels, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, predicted_probabilities),
    }
    return metrics, predicted_labels, predicted_probabilities


def create_comparison_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Turn model metrics into a consistently ordered comparison table."""
    metric_order = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    return pd.DataFrame(results).T.loc[:, metric_order]


def feature_importance_table(model) -> pd.DataFrame:
    """Return transformed feature importances for a fitted tree-based pipeline."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    return (
        pd.DataFrame(
            {
                "feature": preprocessor.get_feature_names_out(),
                "importance": classifier.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def coefficient_table(model) -> pd.DataFrame:
    """Return logistic-regression coefficients with transformed feature names."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    coefficients = pd.DataFrame(
        {
            "feature": preprocessor.get_feature_names_out(),
            "coefficient": classifier.coef_.ravel(),
        }
    )
    return coefficients.assign(absolute_coefficient=lambda x: x["coefficient"].abs()).sort_values(
        "absolute_coefficient", ascending=False
    )
