"""Day 1 logistic regression baseline."""

from sklearn.linear_model import LogisticRegression

from ..config import RANDOM_STATE


def build() -> LogisticRegression:
    """Build the balanced logistic regression baseline."""
    return LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)
