"""Train Phase 1 churn models and save their artifacts."""

from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path

import joblib
from numpy.typing import NDArray
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .config import MODEL_DIR, PREPROCESSOR_PATH
from .data import load_saved_splits, split_fingerprint
from .evaluate import cv_recall, evaluate_classifier
from .features import add_customer_features, make_preprocessor, transform_features
from .model_codes import MODELS, artifact_filename, d4_rf_fe, d5_ann, saved_metadata, write_json
from .prepare_preprocessor import load_preprocessor

Matrix = NDArray | spmatrix


def fit_sklearn(
    name: str, X_train: pd.DataFrame, y_train: pd.Series, shared_train: Matrix,
) -> tuple[BaseEstimator, float]:
    """Run the original CV on raw rows and fit on the shared final representation."""
    if name.startswith("d3_"):
        search = MODELS[name](X_train).fit(X_train, y_train)
        model = search.estimator.named_steps["model"]
        model.set_params(**{key.removeprefix("model__"): value for key, value in search.best_params_.items()})
        validation_recall = float(search.best_score_)
    else:
        model = MODELS[name]()
        if MODELS[name] is d4_rf_fe.build:
            pipeline = Pipeline([
                ("engineer", FunctionTransformer(add_customer_features)),
                ("preprocess", make_preprocessor(add_customer_features(X_train))),
                ("model", model),
            ])
        else:
            pipeline = Pipeline([("preprocess", make_preprocessor(X_train)), ("model", model)])
        validation_recall = cv_recall(pipeline, X_train, y_train)

    return model.fit(shared_train, y_train), validation_recall


def train_model(
    name: str,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    directory: Path,
    data_id: str,
) -> None:
    """Train, score and save one model."""
    print(f"Training {name}")
    day4 = MODELS[name] is d4_rf_fe.build
    train = transform_features(preprocessor, X_train, day4=day4)
    test = transform_features(preprocessor, X_test, day4=day4)
    output = directory / name
    output.mkdir(parents=True, exist_ok=True)
    
    if MODELS[name] is d5_ann.build:
        validation_recall = d5_ann.ann_cv_recall(X_train, y_train)
        model, epochs = d5_ann.fit_ann(X_train, y_train, train)
        probabilities = model.predict_proba(test)[:, 1]
        predictions = probabilities >= 0.5
        params = {
            "hidden_units": [32, 16], "optimizer": "adam", "epochs": epochs,
            "max_epochs": d5_ann.EPOCHS, "batch_size": d5_ann.BATCH_SIZE, "patience": d5_ann.PATIENCE,
        }
        model.model.save(output / artifact_filename(name))

    else:
        model, validation_recall = fit_sklearn(name, X_train, y_train, train)
        predictions = model.predict(test)
        probabilities = model.predict_proba(test)[:, 1]
        estimator = model.named_steps["forest"] if day4 else model
        params = estimator.get_params()
        if day4:
            params["select_k"] = model.named_steps["feature_selection"].k
        joblib.dump(model, output / artifact_filename(name))

    metadata = {
        "name": name, "data_id": data_id,
        "train_date": datetime.now(timezone.utc).isoformat(),
        "metrics": evaluate_classifier(y_test, predictions, probabilities, validation_recall),
        "params": params,
    }
    write_json(output / "metadata.json", metadata)


def train_models(selection: str) -> None:
    """Train on the saved splits using the saved preprocessor."""
    names = list(MODELS) if selection == "all" else [selection]
    if d5_ann.build in (MODELS[name] for name in names) and find_spec("tensorflow") is None:
        raise ValueError("TensorFlow is required for the Keras model. Install the project requirements.")

    X_train, X_test, y_train, y_test = load_saved_splits()
    data_id = split_fingerprint()
    preprocessor = load_preprocessor(PREPROCESSOR_PATH, data_id)
    existing = {} if selection == "all" else saved_metadata(MODEL_DIR)

    if any(info["data_id"] != data_id for info in existing.values()):
        raise ValueError("Prepared data changed. Choose All models to retrain on the new split.")

    for name in names:
        train_model(name, preprocessor, X_train, X_test, y_train, y_test, MODEL_DIR, data_id)
    print(f"Saved {len(names)} model(s) to {MODEL_DIR}")
