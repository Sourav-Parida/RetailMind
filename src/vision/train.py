"""Train and evaluate supported Phase 2 models."""

from datetime import datetime, timezone
from pathlib import Path

from .config import BATCH_SIZE, CATALOG_CLASS_NAMES, FASHION_BATCH_SIZE, FASHION_CLASS_NAMES, MODEL_DIR, SEED
from .data import SPLITS, catalog_dataset, fashion_datasets, load_manifest, manifest_fingerprint
from .evaluate import evaluate_classifier
from .model_codes import CATALOG_CNN, FASHION_CNN, FREE_ITEMS_VAE, MODELS, RESNET_CATALOG, artifact_filename, write_json
from .model_codes.d11_vae import train_and_generate

def train_models(selection: str) -> None:
    """Train one model or all models on their full data splits."""
    if selection not in ("all", *MODELS):
        raise ValueError(f"Unknown model: {selection!r}.")
    try:
        import tensorflow as tf
    except ModuleNotFoundError as error:
        if error.name != "tensorflow":
            raise
        raise RuntimeError("TensorFlow is required. Install it with python -m pip install tensorflow==2.20.0.") from error

    names = MODELS if selection == "all" else (selection,)
    divider = "=" * 72
    for index, name in enumerate(names, start=1):
        print(f"\n{divider}\nModel {index}/{len(names)}: {name}\n{divider}\n", flush=True)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        output = MODEL_DIR / name
        output.mkdir(parents=True, exist_ok=True)

        if name == FASHION_CNN:
            train_fashion_cnn(output)
        elif name == CATALOG_CNN:
            train_catalog_cnn(output)
        elif name == RESNET_CATALOG:
            train_resnet(output)
        elif name == FREE_ITEMS_VAE:
            train_and_generate(output)
            print(f"\nFinished {name}. Saved to {output}\n", flush=True)

    write_json(MODEL_DIR / "class_names.json", {"catalog": CATALOG_CLASS_NAMES, "fashion_mnist": FASHION_CLASS_NAMES})


def train_fashion_cnn(output: Path) -> None:
    """Fit and score the Fashion-MNIST CNN on its own dataset."""
    from .model_codes import d6_cnn

    train, validation, test = fashion_datasets()
    model, trained = d6_cnn.fit_fashion_mnist(train, validation)
    params = {
        "batch_size": FASHION_BATCH_SIZE, "epochs": trained, "max_epochs": d6_cnn.FASHION_EPOCHS,
        "patience": d6_cnn.FASHION_PATIENCE, "learning_rate": d6_cnn.LEARNING_RATE,
    }
    _save_classifier(output, model, test, FASHION_CLASS_NAMES, "fashion_mnist", params)


def train_catalog_cnn(output: Path) -> None:
    """Fit and score the Day 6 CNN on the fixed catalog split."""
    from .model_codes import d6_cnn

    train, validation, test, data_id = _catalog_splits()
    model, trained = d6_cnn.fit_catalog(train, validation, len(CATALOG_CLASS_NAMES))
    params = {
        "batch_size": BATCH_SIZE, "epochs": trained, "max_epochs": d6_cnn.CATALOG_EPOCHS,
        "patience": d6_cnn.CATALOG_PATIENCE, "learning_rate": d6_cnn.LEARNING_RATE,
    }
    _save_classifier(
        output, model, test, CATALOG_CLASS_NAMES, "fashion_product_master_category", params, data_id=data_id,
    )


def train_resnet(output: Path) -> None:
    """Fit both ResNet50 stages and score the saved catalog test split."""
    from .model_codes import d7_resnet50 as d7

    train, validation, test, data_id = _catalog_splits()
    model, stages = d7.fit_transfer(
        d7.transfer_dataset(train, training=True), d7.transfer_dataset(validation),
        len(CATALOG_CLASS_NAMES),
    )
    params = {
        "batch_size": BATCH_SIZE, "epochs": stages["head_epochs"] + stages["fine_tune_epochs"],
        "max_epochs": d7.HEAD_EPOCHS + d7.FINE_TUNE_EPOCHS, "patience": d7.PATIENCE, **stages,
    }
    _save_classifier(
        output, model, d7.transfer_dataset(test), CATALOG_CLASS_NAMES,
        "fashion_product_master_category", params, data_id=data_id,
    )


def _catalog_splits():
    """Load the recorded catalog partitions and their fingerprint."""
    records = load_manifest()
    train, validation, test = (
        catalog_dataset([record for record in records if record.split == split], training=split == "train")
        for split in SPLITS
    )
    return train, validation, test, manifest_fingerprint()


def _save_classifier(
    output: Path, model, test, class_names: tuple[str, ...], dataset: str,
    params: dict[str, object], *, data_id: str | None = None,
) -> None:
    """Evaluate a classifier and save its weights and run metadata."""
    import tensorflow as tf

    name = output.name
    evaluation = evaluate_classifier(model, test, class_names)
    metadata = {
        "name": name,
        "dataset": dataset,
        "data_id": data_id,
        "train_date": datetime.now(timezone.utc).isoformat(),
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "image_size": model.input_shape[1:3],
        "class_names": class_names,
        "metrics": evaluation.metrics,
        "test_count": int(evaluation.confusion.sum()),
        "confusion_matrix": evaluation.confusion.tolist(),
        "per_class": evaluation.per_class,
        "params": {"seed": SEED, "optimizer": "Adam", **params},
    }
    model.save(output / artifact_filename(name))
    write_json(output / "metadata.json", metadata)
    accuracy = evaluation.metrics["accuracy"]
    loss = evaluation.metrics["loss"]
    print(
        f"\nFinished {name}: test accuracy {accuracy:.2%}, loss {loss:.4f} "
        f"(n={metadata['test_count']}). Saved to {output}\n",
        flush=True,
    )


