"""Streamlit app for Phase 2 catalog classification and reports."""

from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st

from src.vision.config import MODEL_DIR, REPORT_DIR
from src.vision.model_codes import (
    CATALOG_CNN, CATALOG_MODELS, FASHION_CNN, FREE_ITEMS_VAE, MODELS, RESNET_CATALOG, artifact_filename,
)
from src.vision.predict import explain_image, load_model, open_image, read_model_metadata, saved_models, top_predictions

MODEL_LABELS = {
    FASHION_CNN: "Day 6 Fashion-MNIST CNN",
    CATALOG_CNN: "Day 6 Catalog CNN",
    RESNET_CATALOG: "Day 7 ResNet50",
    FREE_ITEMS_VAE: "Day 11 Free Items VAE",
}


@st.cache_resource
def cached_model(
    name: str, directory: Path, artifact_version: int, metadata_version: int,
):
    """Cache weights until the local artifact or metadata changes."""
    return load_model(name, directory)


def classifier(name: str, directory: Path):
    """Load the selected local classifier through the shared predictor."""
    folder = directory / name
    return cached_model(
        name, directory, (folder / artifact_filename(name)).stat().st_mtime_ns,
        (folder / "metadata.json").stat().st_mtime_ns,
    )


def show_model_results(directory: Path) -> None:
    """Show metrics and settings for a single trained model."""
    available = saved_models(MODELS, directory)
    if not available:
        st.info("Train a model to view its saved results.")
        return
    name = st.selectbox("Model results", available, format_func=MODEL_LABELS.__getitem__)
    try:
        info = read_model_metadata(name, directory)
    except (OSError, ValueError) as error:
        st.error(f"Could not read the model results: {error}")
        return

    st.caption(f"Dataset: {info['dataset']}")
    if name == FREE_ITEMS_VAE:
        st.caption("Final epoch losses. No classifier accuracy was measured.")
        losses = [(label.replace("_", " "), f"{value:,.4f}") for label, value in info["metrics"].items()]
        st.dataframe(pd.DataFrame(losses, columns=["Loss", "Value"]), hide_index=True, use_container_width=True)
    else:
        accuracy, loss = st.columns(2)
        accuracy.metric("Test accuracy", f"{info['metrics']['accuracy']:.2%}")
        loss.metric("Test loss", f"{info['metrics']['loss']:.4f}")
        st.caption(f"Held-out images: {info['test_count']:,}")
        per_class = pd.DataFrame.from_dict(
            {label: info["per_class"][label] for label in info["class_names"]}, orient="index",
        ).rename_axis("Class")
        with st.expander("Per-class scores"):
            st.dataframe(per_class, use_container_width=True)

    st.subheader("Training parameters")
    parameters = pd.DataFrame(
        [(label.replace("_", " "), str(value)) for label, value in info["params"].items()],
        columns=["Parameter", "Value"],
    )
    st.dataframe(parameters, hide_index=True, use_container_width=True)


def show_synthetic(directory: Path) -> None:
    """Show Day 11 candidates and their review outcome."""
    st.warning("Not approved for training. No classifier augmentation comparison or improvement was measured.")
    grid = directory / "vae" / "sample_grid.png"
    notes = directory / "vae" / "review_notes.md"
    if grid.is_file():
        st.image(str(grid), caption="Free Items VAE candidates", use_container_width=True)
    else:
        st.info("Train the Day 11 VAE to generate a sample grid.")
    if notes.is_file():
        st.markdown(notes.read_text(encoding="utf-8"))


def main() -> None:
    """Render the product vision workflow with a shared image upload."""
    st.set_page_config(page_title="RetailMind Product Vision", layout="wide")
    st.title("Product vision")
    upload = st.file_uploader("Upload a catalog photo", type=["jpg", "jpeg", "png", "webp"])
    image: Image.Image | None = None
    if upload is not None:
        try:
            image = open_image(upload.getvalue())
        except (OSError, ValueError) as error:
            st.error(f"Could not read the uploaded photo: {error}")
    classify, explain, results, synthetic = st.tabs(["Classify", "Explain", "Model results", "Synthetic images"])
    with classify:
        available = saved_models(CATALOG_MODELS, MODEL_DIR)
        if available:
            selected = st.selectbox("Catalog classifier", available, format_func=MODEL_LABELS.__getitem__)
            if image is not None:
                st.image(image, width=260)
            if st.button("Classify photo", disabled=image is None, type="primary") and image is not None:
                try:
                    model, classes = classifier(selected, MODEL_DIR)
                    for label, probability in top_predictions(model, classes, image, selected):
                        st.progress(probability, text=f"{label}: {probability:.2%}")
                except (OSError, ValueError, ImportError) as error:
                    st.error(f"Classification failed: {error}")
        else:
            st.info("Train a catalog CNN or ResNet50 to enable classification.")
    with explain:
        st.caption("Grad-CAM shows image regions that contribute to Day 7 ResNet50's prediction.")
        if st.button("Explain with ResNet50", disabled=image is None) and image is not None:
            try:
                model, _ = classifier(RESNET_CATALOG, MODEL_DIR)
                original, overlay = st.columns(2)
                original.image(image, caption="Uploaded photo", use_container_width=True)
                overlay.image(explain_image(model, image), caption="Grad-CAM overlay", use_container_width=True)
            except (OSError, ValueError, ImportError) as error:
                st.error(f"Grad-CAM failed: {error}")
    with results:
        show_model_results(MODEL_DIR)
    with synthetic:
        show_synthetic(REPORT_DIR)


if __name__ == "__main__":
    main()
