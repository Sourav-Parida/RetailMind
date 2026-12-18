"""Load the Telco data and write reproducible processed splits."""

import argparse
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import (
    CV_FOLDS, DATA_FILENAMES, PROCESSED_DIR, RANDOM_STATE, RAW_DIR,
    TARGET_COLUMN, TEST_SIZE,
)

def find_dataset(data_dir: str | Path = RAW_DIR) -> Path:
    """Find a supported Telco CSV in the project's data directory."""
    directory = Path(data_dir)
    for filename in DATA_FILENAMES:
        candidate = directory / filename
        if candidate.is_file():
            return candidate

    expected = ", ".join(DATA_FILENAMES)
    raise FileNotFoundError(
        f"No Telco Customer Churn CSV found in {directory}. "
        f"Place the downloaded dataset there using one of these names: {expected}"
    )


def load_data(file_path: str | Path | None = None) -> pd.DataFrame:
    """Load the dataset from an explicit path or the project's data directory."""
    path = Path(file_path) if file_path is not None else find_dataset()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def load_customer_csv(source: Path | BinaryIO) -> pd.DataFrame:
    """Read prediction input while preserving customer IDs as text."""
    return pd.read_csv(source, dtype={"customerID": "string"})


def prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean the target and return model features and a binary churn target."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError("Dataset must include the 'Churn' target column.")

    target = data[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if target.isna().any():
        invalid_targets = data.loc[target.isna(), TARGET_COLUMN].drop_duplicates().tolist()
        raise ValueError(
            "Unexpected or missing values in 'Churn'; expected only 'Yes' and "
            f"'No'. Invalid values: {invalid_targets}"
        )

    features = clean_features(data)
    if features.empty or features.shape[1] == 0:
        raise ValueError("Dataset must include at least one usable feature column.")

    return features, target.astype(int)


def split_data(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create the fixed stratified split used across models."""
    class_counts = target.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError(
            "A stratified train/test split requires both churn classes with at "
            "least two rows each."
        )

    return train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )


def make_cv() -> StratifiedKFold:
    """Return the shared three-fold stratified cross-validation strategy."""
    return StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def get_train_test_data(
    data_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load, prepare, and split the dataset for a standalone project stage."""
    features, target = prepare_data(load_data(data_path))
    return split_data(features, target)


def clean_features(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the same raw-value cleanup during training and inference."""
    features = data.drop(columns=["customerID", TARGET_COLUMN], errors="ignore")
    if "TotalCharges" in features.columns:
        features["TotalCharges"] = pd.to_numeric(features["TotalCharges"], errors="coerce")
    return features


def save_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    directory: Path = PROCESSED_DIR,
) -> None:
    """Write cleaned rows and their numeric targets, without fitting anything."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, features, target in (
        ("train", X_train, y_train),
        ("test", X_test, y_test),
    ):
        path = directory / f"{name}.csv"
        features.assign(**{TARGET_COLUMN: target}).to_csv(path, index=False)
        print(f"Wrote {len(features)} rows to {path}")


def load_saved_splits(
    directory: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the prepared CSVs instead of splitting the raw dataset again."""
    paths = [directory / filename for filename in ("train.csv", "test.csv")]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Prepared data is missing. Run menu option 1 first.")
    train, test = (pd.read_csv(path, float_precision="round_trip") for path in paths)
    y_train = train.pop(TARGET_COLUMN)
    y_test = test.pop(TARGET_COLUMN)
    return train, test, y_train, y_test


def split_fingerprint(directory: Path = PROCESSED_DIR) -> str:
    """Identify the exact saved train and test files."""
    digest = sha256()
    for filename in ("train.csv", "test.csv"):
        digest.update((directory / filename).read_bytes())
    return digest.hexdigest()


def main() -> None:
    """Prepare the Phase 1 train and test CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Optional alternative Telco CSV.")
    args = parser.parse_args()
    save_splits(*get_train_test_data(args.data))


if __name__ == "__main__":
    main()
