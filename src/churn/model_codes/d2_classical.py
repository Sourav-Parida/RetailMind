"""Day 2 classical candidates."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..config import RANDOM_STATE


def build_decision_tree() -> DecisionTreeClassifier:
    """Build the balanced decision tree."""
    return DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")


def build_random_forest() -> RandomForestClassifier:
    """Build the balanced random forest."""
    return RandomForestClassifier(
        n_estimators=250, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1,
    )


def build_svm() -> SVC:
    """Build the balanced RBF SVM with probability estimates."""
    return SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)
