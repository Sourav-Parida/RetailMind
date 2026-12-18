"""Predict churn using a saved model and preprocessor."""

from collections.abc import Mapping
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import BEST_MODEL_FILENAME, MODEL_DIR, PREPROCESSOR_PATH
from .data import clean_features
from .features import transform_features
from .model_codes import MODELS, artifact_filename, d4_rf_fe, d5_ann, read_metadata


def best_model_name(directory: Path = MODEL_DIR) -> str:
    """Read the best model name chosen by the report."""
    path = directory / BEST_MODEL_FILENAME
    if not path.is_file():
        raise FileNotFoundError("No best model selected. Generate the comparison report (menu option 3).")
    report = json.loads(path.read_text(encoding="utf-8"))
    return report["default"]


def load_model(path: Path):
    """Load an sklearn model or a Keras model."""
    if path.suffix == ".joblib":
        return joblib.load(path)

    try:
        from tensorflow.keras.models import load_model as load_keras_model
    except ModuleNotFoundError as error:
        if error.name != "tensorflow":
            raise
        raise RuntimeError("TensorFlow is needed to load the Keras model.") from error
    return d5_ann.Ann(load_keras_model(path, compile=False))


def predict(customers, model: str | None = None, *, directory: Path = MODEL_DIR) -> pd.DataFrame:
    """Load one model, prepare the customer rows, and return predictions."""
    if model is None:
        model = best_model_name(directory)
    if model not in MODELS:
        raise ValueError(f"Unknown or untrained model: {model!r}.")

    model_folder = directory / model
    model_file = model_folder / artifact_filename(model)
    metadata_file = model_folder / "metadata.json"
    if not model_file.is_file() or not metadata_file.is_file():
        raise ValueError(f"Unknown or untrained model: {model!r}.")

    preprocessor_file = directory / PREPROCESSOR_PATH.name
    if not preprocessor_file.is_file():
        raise FileNotFoundError("No preprocessor found. Run menu option 1 first.")
    
    preprocessor = joblib.load(preprocessor_file)
    metadata = read_metadata(metadata_file)
    prepared_data_id = getattr(preprocessor, "churn_data_id_", None)
    if prepared_data_id is not None and metadata.get("data_id") != prepared_data_id:
        raise ValueError(f"{model!r} was trained on a different split. Retrain the models first.")

    # A single customer becomes a table with one row.
    if isinstance(customers, Mapping):
        customers = [customers]
    if not isinstance(customers, pd.DataFrame):
        customers = pd.DataFrame.from_records(customers)
    if customers.empty:
        raise ValueError("Provide at least one customer with feature values.")

    feature_columns = []
    for name, _, columns in preprocessor.transformers_:
        if name in ("numeric", "categorical"):
            feature_columns.extend(columns)

    missing = [column for column in feature_columns if column not in customers]
    if missing:
        raise ValueError(f"Missing customer features: {', '.join(missing)}.")
    features = clean_features(customers)[feature_columns]
    features = features.where(features.notna(), float("nan"))
    day4 = MODELS[model] is d4_rf_fe.build
    inputs = transform_features(preprocessor, features, day4=day4)

    trained_model = load_model(model_file)
    probabilities = trained_model.predict_proba(inputs)[:, 1]  # Column 1 is churn.
    if model_file.suffix == ".keras":
        labels = probabilities >= 0.5
    else:
        labels = trained_model.predict(inputs)  # Use the model's own Yes/No rule.

    return pd.DataFrame({
        "churn_probability": probabilities,
        "prediction": ["Yes" if label == 1 else "No" for label in labels],
        "model_used": model,
    }, index=customers.index)


def predict_batch(
    customers: pd.DataFrame, model: str | None = None, *, directory: Path = MODEL_DIR,
) -> pd.DataFrame:
    """Predict for CSV rows and keep customer IDs when provided."""
    results = predict(customers, model, directory=directory)
    results.insert(0, "row", range(1, len(results) + 1))
    if "customerID" in customers:
        results.insert(1, "customerID", customers["customerID"])
    return results
