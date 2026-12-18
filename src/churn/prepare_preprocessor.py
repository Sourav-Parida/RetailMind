"""Prepare and save the data splits and shared preprocessor."""

from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer

from .config import PREPROCESSOR_PATH, PROCESSED_DIR
from .data import get_train_test_data, save_splits, split_fingerprint
from .features import add_customer_features, make_shared_preprocessor

def prepare_preprocessor() -> None:
    """Split the source data and fit preprocessing only on the training rows."""
    X_train, X_test, y_train, y_test = get_train_test_data()
    preprocessor = make_shared_preprocessor(X_train).fit(add_customer_features(X_train))

    PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_splits(X_train, X_test, y_train, y_test, directory=PROCESSED_DIR)
    preprocessor.churn_data_id_ = split_fingerprint(PROCESSED_DIR)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"Saved fitted preprocessor to {PREPROCESSOR_PATH}")


def load_preprocessor(path: Path, data_id: str) -> ColumnTransformer:
    """Load the preprocessor made for the saved splits; never fit during training."""
    if not path.is_file():
        raise FileNotFoundError("Saved preprocessor is missing. Run menu option 1 first.")
    preprocessor = joblib.load(path)
    if getattr(preprocessor, "churn_data_id_", None) != data_id:
        raise ValueError("The preprocessor does not match the saved splits. Run menu option 1 again.")
    return preprocessor
