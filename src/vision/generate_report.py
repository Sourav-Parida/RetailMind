"""Export measured results for each trained Phase 2 model."""

import argparse
from pathlib import Path

import pandas as pd

from .config import CATALOG_CLASS_NAMES, MODEL_DIR, REPORT_DIR
from .data import manifest_fingerprint
from .model_codes import CATALOG_MODELS, FREE_ITEMS_VAE, MODELS
from .predict import read_model_metadata, saved_models


def generate_report() -> list[Path]:
    """Export results for available models without ranking them."""
    model_dir = MODEL_DIR
    report_dir = REPORT_DIR
    available = saved_models(MODELS, model_dir)
    if not available:
        raise FileNotFoundError("Train at least one model before exporting results.")

    split_id = manifest_fingerprint() if set(available).intersection(CATALOG_MODELS) else None
    report_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in available:
        info = read_model_metadata(name, model_dir)
        if name in CATALOG_MODELS and (
            info["data_id"] != split_id or info["class_names"] != list(CATALOG_CLASS_NAMES)
        ):
            raise ValueError(f"{name} does not match the current catalog split and labels; retrain it.")
        summary = report_dir / f"{name}_metrics.csv"
        details = (
            {key: info[key] for key in ("candidates_generated", "approved", "classifier_augmentation_comparison")}
            if name == FREE_ITEMS_VAE else {"test_count": info["test_count"]}
        )
        pd.DataFrame([{
            "dataset": info["dataset"], "data_id": info["data_id"],
            **info["metrics"], **details,
        }]).to_csv(summary, index=False)
        pd.DataFrame(list(info["params"].items()), columns=["parameter", "value"]).to_csv(
            report_dir / f"{name}_parameters.csv", index=False,
        )
        if name != FREE_ITEMS_VAE:
            names = info["class_names"]
            confusion = pd.DataFrame(info["confusion_matrix"], index=names, columns=names).rename_axis("actual")
            confusion.to_csv(report_dir / f"{name}_confusion_matrix.csv")
            per_class = pd.DataFrame.from_dict(
                {label: info["per_class"][label] for label in names}, orient="index",
            ).rename_axis("class")
            per_class.to_csv(report_dir / f"{name}_per_class.csv")
        written.append(summary)
        print(f"Exported results for {name}: {summary}")
    return written


def main() -> None:
    """Export individual reports from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        generate_report()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Report failed: {error}\n")


if __name__ == "__main__":
    main()
