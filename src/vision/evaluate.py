"""Evaluate vision classifiers with a fixed class order."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss


@dataclass(frozen=True)
class ClassificationEvaluation:
    """Held-out metrics and class-level diagnostics."""

    metrics: dict[str, float]
    confusion: np.ndarray
    per_class: dict


def evaluate_predictions(
    labels: np.ndarray, probabilities: np.ndarray, class_names: tuple[str, ...],
) -> ClassificationEvaluation:
    """Score sparse labels against softmax outputs."""
    if not len(labels) or probabilities.shape != (len(labels), len(class_names)):
        raise ValueError("Expected one probability per class for every test label.")
    indices = list(range(len(class_names)))
    predictions = probabilities.argmax(axis=1)
    return ClassificationEvaluation(
        metrics={
            "accuracy": float(accuracy_score(labels, predictions)),
            "loss": float(log_loss(labels, probabilities, labels=indices)),
        },
        confusion=confusion_matrix(labels, predictions, labels=indices),
        per_class=classification_report(
            labels, predictions, labels=indices, target_names=class_names,
            output_dict=True, zero_division=0,
        ),
    )


def evaluate_classifier(
    model, dataset, class_names: tuple[str, ...],
) -> ClassificationEvaluation:
    """Collect predictions and labels together in one pass over test batches."""
    labels = []
    probabilities = []
    for images, targets in dataset:
        labels.append(np.asarray(targets))
        probabilities.append(np.asarray(model(images, training=False)))
    if not labels:
        raise ValueError("The evaluation dataset is empty.")
    return evaluate_predictions(np.concatenate(labels), np.concatenate(probabilities), class_names)
