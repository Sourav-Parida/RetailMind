"""Load registered vision classifiers and predict or explain images."""

from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageOps

from .config import CATALOG_CLASS_NAMES, FASHION_CLASS_NAMES, MODEL_DIR
from .model_codes import CLASSIFIERS, FASHION_CNN, FREE_ITEMS_VAE, RESNET_CATALOG, artifact_filename


def saved_models(names: tuple[str, ...], directory: Path) -> list[str]:
    """List models with both metadata and their weights present."""
    available = []
    for name in names:
        folder = directory / name
        weights = ("encoder.keras", "decoder.keras") if name == FREE_ITEMS_VAE else (artifact_filename(name),)
        if all((folder / filename).is_file() for filename in ("metadata.json", *weights)):
            available.append(name)
    return available


def read_model_metadata(name: str, directory: Path) -> dict[str, object]:
    """Read the metrics and settings recorded when a model was trained."""
    path = directory / name / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(name: str, directory: Path = MODEL_DIR):
    """Load a classifier and verify its saved label order and shape."""
    if name not in CLASSIFIERS:
        raise ValueError(f"Unknown vision classifier: {name!r}.")
    folder = directory / name
    metadata = read_model_metadata(name, directory)
    classes = tuple(metadata["class_names"])
    expected = FASHION_CLASS_NAMES if name == FASHION_CNN else CATALOG_CLASS_NAMES
    if classes != expected:
        raise ValueError(f"Unexpected class order for {name}.")

    import tensorflow as tf

    model = tf.keras.models.load_model(folder / artifact_filename(name), compile=False)
    if tuple(model.input_shape[1:3]) != tuple(metadata["image_size"]) or model.output_shape[-1] != len(classes):
        raise ValueError(f"The saved model shape does not match metadata for {name}.")
    return model, classes


def open_image(image: bytes | Path) -> Image.Image:
    """Read an uploaded or local image with its intended orientation."""
    with Image.open(BytesIO(image) if isinstance(image, bytes) else image) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def image_input(image: Image.Image, model, name: str):
    """Resize and apply exactly the preprocessing expected at inference."""
    import tensorflow as tf

    _, height, width, channels = model.input_shape
    pixels = tf.keras.utils.img_to_array(image.convert("L" if channels == 1 else "RGB"))
    inputs = tf.image.resize(pixels, (height, width))[None, ...]
    if name == RESNET_CATALOG:
        inputs = tf.keras.applications.resnet50.preprocess_input(inputs)
    return inputs


def top_predictions(
    model, classes: tuple[str, ...], image: Image.Image, name: str,
) -> list[tuple[str, float]]:
    """Return the three most probable labels."""
    probabilities = model(image_input(image, model, name), training=False).numpy()[0]
    indices = probabilities.argsort()[::-1][:3]
    return [(classes[index], float(probabilities[index])) for index in indices]


def explain_image(model, image: Image.Image) -> Image.Image:
    """Explain a D7 catalog prediction with a Grad-CAM overlay."""
    from .gradcam import grad_cam

    _, overlay = grad_cam(model, image_input(image, model, RESNET_CATALOG), image)
    return overlay
