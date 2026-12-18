"""Shared feature preprocessing and optional Day 4 feature engineering."""

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_customer_features(input_frame: pd.DataFrame) -> pd.DataFrame:
    """Create the explainable Day 4 features used by the notebook."""
    engineered = input_frame.copy()

    if "tenure" in engineered.columns:
        tenure = pd.to_numeric(engineered["tenure"], errors="coerce")
        engineered["tenure_group"] = pd.cut(
            tenure,
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"],
        ).astype("object")

    if {"TotalCharges", "tenure"}.issubset(engineered.columns):
        total = pd.to_numeric(engineered["TotalCharges"], errors="coerce")
        tenure = pd.to_numeric(engineered["tenure"], errors="coerce").replace(
            0, np.nan
        )
        engineered["average_charge_per_month"] = total / tenure

    if "Contract" in engineered.columns:
        engineered["is_month_to_month"] = (
            engineered["Contract"] == "Month-to-month"
        ).astype(int)

    if "PaymentMethod" in engineered.columns:
        engineered["uses_electronic_check"] = (
            engineered["PaymentMethod"] == "Electronic check"
        ).astype(int)

    return engineered


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build numeric and categorical preprocessing fitted within each pipeline."""
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )

    if not transformers:
        raise ValueError("Cannot preprocess a dataset without usable features.")

    return ColumnTransformer(transformers=transformers)


def make_shared_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build one transformer with a separate output block for Day 4 features."""
    engineered = add_customer_features(features)
    extras = engineered.drop(columns=features.columns)
    base = make_preprocessor(features)
    extra_transformers = make_preprocessor(extras).transformers if not extras.empty else []
    return ColumnTransformer([
        *base.transformers,
        *((f"d4_{name}", transformer, columns)
          for name, transformer, columns in extra_transformers),
    ])


def transform_features(
    preprocessor: ColumnTransformer,
    features: pd.DataFrame,
    *,
    day4: bool = False,
) -> np.ndarray | spmatrix:
    """Use fitted base columns for all models and engineered columns only for Day 4."""
    if day4:
        transformed = preprocessor.transform(add_customer_features(features))
        # Match the original Day 4 order: all numeric columns, then all categoricals.
        blocks = preprocessor.output_indices_
        order = [
            np.arange(blocks[name].start, blocks[name].stop)
            for name in ("numeric", "d4_numeric", "categorical", "d4_categorical")
            if name in blocks
        ]
        return transformed[:, np.concatenate(order)]

    # Missing placeholders satisfy the fitted column schema; their output is discarded.
    prepared = features.reindex(columns=preprocessor.feature_names_in_)
    transformed = preprocessor.transform(prepared)
    base_width = sum(
        columns.stop - columns.start
        for name, columns in preprocessor.output_indices_.items()
        if name in {"numeric", "categorical"}
    )
    return transformed[:, :base_width]
