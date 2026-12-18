"""Save example Day 8 overlays from correct and incorrect test predictions."""

import argparse
from pathlib import Path
import random

from ..config import MODEL_DIR, RAW_DIR, REPORT_DIR, SEED
from ..data import load_manifest
from ..predict import explain_image, load_model, open_image, top_predictions
from . import RESNET_CATALOG


def save_examples(*, per_outcome: int = 3) -> dict[str, int]:
    """Select and save up to three overlays per outcome."""
    model, classes = load_model(RESNET_CATALOG, MODEL_DIR)
    test = [row for row in load_manifest() if row.split == "test"]
    random.Random(SEED).shuffle(test)
    destination = REPORT_DIR / "gradcam"
    destination.mkdir(parents=True, exist_ok=True)
    counts = {"correct": 0, "incorrect": 0}
    for row in test:
        image = open_image(RAW_DIR / row.path)
        predicted, _ = top_predictions(model, classes, image, RESNET_CATALOG)[0]
        outcome = "correct" if predicted == row.label else "incorrect"
        if counts[outcome] >= per_outcome:
            continue
        overlay = explain_image(model, image)
        stem = Path(row.path).stem
        label = f"{row.label}_as_{predicted}".replace(" ", "_").lower()
        overlay.save(destination / f"{outcome}_{stem}_{label}.png")
        counts[outcome] += 1
        if all(count == per_outcome for count in counts.values()):
            break
    print(f"Saved overlays to {destination}: {counts}")
    if any(count < per_outcome for count in counts.values()):
        print("The test set did not supply enough examples of both outcomes.")
    return counts


def main() -> None:
    """Generate example explanations from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        save_examples()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Grad-CAM failed: {error}\n")


if __name__ == "__main__":
    main()
