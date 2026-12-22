"""Day 3 recall-based searches over the original parameter grids."""

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from ..data import make_cv
from ..evaluate import CV_SCORING
from ..features import make_preprocessor
from . import d2_classical


def _build_search(
    features: pd.DataFrame, estimator: BaseEstimator, parameter_grid: dict[str, list],
) -> GridSearchCV:
    """Fit preprocessing within each training fold during search."""
    pipeline = Pipeline([("preprocess", make_preprocessor(features)), ("model", estimator)])
    return GridSearchCV(
        pipeline, parameter_grid, scoring=CV_SCORING, cv=make_cv(), n_jobs=1, refit=False,
    )


def build_decision_tree(features: pd.DataFrame) -> GridSearchCV:
    """Build the original decision tree parameter search."""
    return _build_search(features, d2_classical.build_decision_tree(), {
        "model__max_depth": [4, 8, None],
        "model__min_samples_leaf": [1, 5],
    })


def build_random_forest(features: pd.DataFrame) -> GridSearchCV:
    """Build the original random forest parameter search."""
    return _build_search(features, d2_classical.build_random_forest(), {
        "model__n_estimators": [150, 250],
        "model__max_depth": [None, 10],
        "model__min_samples_leaf": [1, 3],
    })


def build_svm(features: pd.DataFrame) -> GridSearchCV:
    """Build the original RBF SVM parameter search."""
    return _build_search(features, d2_classical.build_svm(), {
        "model__C": [0.5, 1, 3],
        "model__gamma": ["scale", "auto"],
    })
