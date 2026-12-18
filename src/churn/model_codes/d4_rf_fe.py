"""Day 4 random forest with supervised feature selection."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from ..config import RANDOM_STATE


def build() -> Pipeline:
    """Keep the original top-30 ANOVA selection and forest settings."""
    return Pipeline([
        ("feature_selection", SelectKBest(f_classif, k=30)),
        ("forest", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
