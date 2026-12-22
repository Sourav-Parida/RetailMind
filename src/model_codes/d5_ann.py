"""Day 5 network trained on shared sklearn features."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import issparse, spmatrix
from sklearn.model_selection import train_test_split

from ..config import RANDOM_STATE, TEST_SIZE
from ..data import make_cv
from ..evaluate import churn_recall
from ..features import make_preprocessor

if TYPE_CHECKING:
    from tensorflow.keras import Model

EPOCHS = 100
BATCH_SIZE = 32
PATIENCE = 8


class Ann:
    """Expose sklearn-style positive/negative probabilities for Keras."""

    def __init__(self, model: Model) -> None:
        self.model = model

    def fit(
        self, features: NDArray, target: NDArray, *, epochs: int = EPOCHS, **kwargs: object,
    ) -> Ann:
        """Fit the network with the original batch size and shuffling."""
        self.history = self.model.fit(
            features, target, epochs=epochs, batch_size=BATCH_SIZE,
            shuffle=True, verbose=0, **kwargs,
        )
        return self

    def predict_proba(self, features: NDArray) -> NDArray:
        """Return probabilities in class order 0, 1."""
        positive = self.model.predict(as_dense(features), verbose=0).ravel()
        return np.column_stack((1 - positive, positive))


def as_dense(features: NDArray) -> NDArray:
    """Convert sklearn output to dense float32 for Keras."""
    return np.asarray(features.toarray() if issparse(features) else features, dtype=np.float32)


def build(n_features: int) -> Ann:
    """Build the original 32/16-unit sigmoid classifier."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(n_features,)),
        tf.keras.layers.Dense(32, activation="relu", name="hidden_1"),
        tf.keras.layers.Dense(16, activation="relu", name="hidden_2"),
        tf.keras.layers.Dense(1, activation="sigmoid", name="churn_probability"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
    ])
    return Ann(model)


def fit_ann(X_train: pd.DataFrame, y_train: pd.Series, shared_train: NDArray | spmatrix) -> tuple[Ann, int]:
    """Pick an epoch using fold-local preprocessing, then refit with shared inputs."""
    from tensorflow.keras.callbacks import EarlyStopping

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=TEST_SIZE, stratify=y_train, random_state=RANDOM_STATE,
    )
    preprocessor = make_preprocessor(X_fit)
    fit = as_dense(preprocessor.fit_transform(X_fit))
    val = as_dense(preprocessor.transform(X_val))
    candidate = build(fit.shape[1]).fit(
        fit, y_fit.to_numpy(),
        validation_data=(val, y_val.to_numpy()),
        callbacks=[EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)],
    )
    epochs = candidate.history.history["val_loss"].index(min(candidate.history.history["val_loss"])) + 1
    model = build(shared_train.shape[1])
    return model.fit(as_dense(shared_train), y_train.to_numpy(), epochs=epochs), epochs


def ann_cv_recall(X_train: pd.DataFrame, y_train: pd.Series) -> float:
    """Measure ANN recall on unseen folds, using early stopping inside each fold."""
    scores = []
    for fit_index, validation_index in make_cv().split(X_train, y_train):
        X_fit = X_train.iloc[fit_index]
        y_fit = y_train.iloc[fit_index]
        preprocessor = make_preprocessor(X_fit)
        model, _ = fit_ann(X_fit, y_fit, preprocessor.fit_transform(X_fit))
        probabilities = model.predict_proba(preprocessor.transform(X_train.iloc[validation_index]))[:, 1]
        scores.append(churn_recall(y_train.iloc[validation_index], probabilities >= 0.5))
    return float(sum(scores) / len(scores))
