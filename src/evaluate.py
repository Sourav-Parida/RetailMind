"""Shared metrics for binary churn prediction."""

from numpy.typing import ArrayLike
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score

from .data import make_cv

CV_SCORING = "recall"


def churn_recall(target: ArrayLike, predictions: ArrayLike) -> float:
    """Measure recall for the positive churn class."""
    return float(recall_score(target, predictions, zero_division=0))


def cv_recall(estimator: BaseEstimator, features: pd.DataFrame, target: pd.Series) -> float:
    """Return mean training CV recall for a sklearn estimator or pipeline."""
    return float(cross_val_score(
        estimator, features, target, scoring=CV_SCORING, cv=make_cv(), n_jobs=1,
    ).mean())


def evaluate_classifier(
    target: ArrayLike,
    predictions: ArrayLike,
    probabilities: ArrayLike,
    cv_recall_score: float,
) -> dict[str, float]:
    """Combine the training CV score and held-out binary metrics."""
    return {
        "cv_recall": cv_recall_score,
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": churn_recall(target, predictions),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }
