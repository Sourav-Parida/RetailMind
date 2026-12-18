"""Canonical model IDs and local artifact names."""

import json
from pathlib import Path

FASHION_CNN = "d6_cnn_fashion_mnist"
CATALOG_CNN = "d6_cnn_catalog"
D6_MODELS = (FASHION_CNN, CATALOG_CNN)
RESNET_CATALOG = "d7_resnet50_catalog"
FREE_ITEMS_VAE = "d11_vae_free_items"
CATALOG_MODELS = (CATALOG_CNN, RESNET_CATALOG)
CLASSIFIERS = (FASHION_CNN, *CATALOG_MODELS)
MODELS = (*CLASSIFIERS, FREE_ITEMS_VAE)


def artifact_filename(name: str) -> str:
    """Use the registry key as the Keras artifact stem."""
    return f"{name}.keras"


def write_json(path: Path, data: dict[str, object]) -> None:
    """Write human-readable model metadata."""
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
