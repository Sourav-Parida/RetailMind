"""Canonical model names and their builders."""

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

from . import d1_logreg, d2_classical, d3_tuned, d4_rf_fe, d5_ann

MODELS: dict[str, Callable[..., object]] = {
    "d1_logistic_regression": d1_logreg.build,
    "d2_decision_tree": d2_classical.build_decision_tree,
    "d2_random_forest": d2_classical.build_random_forest,
    "d2_svm": d2_classical.build_svm,
    "d3_tuned_decision_tree": d3_tuned.build_decision_tree,
    "d3_tuned_random_forest": d3_tuned.build_random_forest,
    "d3_tuned_svm": d3_tuned.build_svm,
    "d4_random_forest_top_features": d4_rf_fe.build,
    "d5_keras_ann": d5_ann.build,
}


def artifact_filename(name: str) -> str:
    """Use the canonical model name as the artifact stem."""
    extension = "keras" if MODELS[name] is d5_ann.build else "joblib"
    return f"{name}.{extension}"


def read_metadata(path: Path) -> dict[str, Any]:
    """Read metadata, accepting scores saved in the old top-level format."""
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if "cv_recall" in metadata:
        metadata["metrics"].setdefault("cv_recall", metadata.pop("cv_recall"))
    return metadata


def saved_metadata(directory: Path) -> dict[str, dict[str, Any]]:
    """Read saved metrics without loading sklearn or Keras artifacts."""
    metadata = {}
    for name in MODELS:
        path = directory / name / "metadata.json"
        if path.is_file():
            metadata[name] = read_metadata(path)
    return metadata


def write_json(path: Path, contents: dict[str, Any]) -> None:
    """Write readable artifact metadata."""
    path.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
