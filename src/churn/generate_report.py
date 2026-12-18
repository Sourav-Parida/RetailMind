"""Build Phase 1 comparison reports and select the default model."""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from .config import BEST_MODEL_FILENAME, MODEL_DIR, REPORT_DIR
from .model_codes import artifact_filename, saved_metadata, write_json

def write_reports(directory: Path, metadata: dict[str, Any], best: str) -> None:
    """Write a held-out comparison table and horizontal bar chart."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = [
        {
            "model": name, "default": name == best,
            "cv_recall": info["metrics"].get("cv_recall"), **info["metrics"],
        }
        for name, info in metadata.items()
    ]
    metrics = pd.DataFrame(rows).sort_values(["cv_recall", "default", "model"], ascending=[False, False, True])
    metrics.to_csv(directory / "metrics_comparison.csv", index=False)
    figure = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    metrics.set_index("model")[["cv_recall"]].iloc[::-1].plot.barh(ax=axes, xlim=(0, 1), legend=False)
    axes.set(xlabel="Training CV recall", ylabel="", title="Phase 1 churn model comparison")
    figure.savefig(directory / "metrics_comparison.png", dpi=140)


def generate_report(
    model_dir: Path = MODEL_DIR,
    report_dir: Path = REPORT_DIR,
) -> str:
    """Write the ranked CSV and chart, then save the winning model's score."""
    metadata = {
        name: info for name, info in saved_metadata(model_dir).items()
        if (model_dir / name / artifact_filename(name)).is_file()
    }
    eligible = [name for name, info in metadata.items() if "cv_recall" in info["metrics"]]
    if not eligible:
        raise ValueError("No saved CV recall scores found. Train at least one model first.")
    best = min(eligible, key=lambda name: (-metadata[name]["metrics"]["cv_recall"], name))
    metrics = metadata[best]["metrics"]
    report_dir.mkdir(parents=True, exist_ok=True)
    write_reports(report_dir, metadata, best)
    write_json(model_dir / BEST_MODEL_FILENAME, {
        "default": best,
        "artifact": (Path(best) / artifact_filename(best)).as_posix(),
        "metric": "cv_recall",
        "score": metrics["cv_recall"],
        "test_metrics": {key: value for key, value in metrics.items() if key != "cv_recall"},
    })
    print(f"Wrote comparison to {report_dir / 'metrics_comparison.csv'}")
    print(f"Best model: {best} (CV recall {metrics['cv_recall']:.4f})")
    return best


def main() -> None:
    """Regenerate reports from saved model metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        generate_report()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Report failed: {error}\n")


if __name__ == "__main__":
    main()
