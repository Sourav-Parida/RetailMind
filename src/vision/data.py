"""Create and load the fixed catalog split and build image datasets."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random

from .config import (
    BATCH_SIZE, CATALOG_CLASS_NAMES, CATALOG_MANIFEST, FASHION_BATCH_SIZE,
    IMAGE_SIZE, RAW_DIR, SEED,
)

SPLITS = ("train", "validation", "test")
FIELDS = ("path", "label", "label_id", "split", "article_type")


@dataclass(frozen=True)
class CatalogRecord:
    """A catalog image, identified by a path relative to the raw directory."""

    path: str
    label: str
    label_id: int
    split: str = ""
    article_type: str = ""


def catalog_records(raw_dir: Path = RAW_DIR) -> list[CatalogRecord]:
    """Read class folders or the original styles.csv and images layout."""
    layouts = (raw_dir, raw_dir / "myntradataset")
    styles = next((folder / "styles.csv" for folder in layouts if (folder / "styles.csv").is_file()), None)
    records = []
    folders = any((raw_dir / label).is_dir() for label in CATALOG_CLASS_NAMES)
    if styles is not None:
        with styles.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not {"id", "masterCategory"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"{styles.name} must contain id and masterCategory columns.")
            for row in reader:
                label = (row.get("masterCategory") or "").strip()
                product_id = (row.get("id") or "").strip()
                if label not in CATALOG_CLASS_NAMES or not product_id.isdecimal():
                    continue
                directory = raw_dir / label if folders else styles.parent / "images"
                path = directory / f"{product_id}.jpg"
                if path.is_file():
                    records.append(CatalogRecord(
                        path.relative_to(raw_dir).as_posix(), label, CATALOG_CLASS_NAMES.index(label),
                        article_type=(row.get("articleType") or "").strip(),
                    ))
    elif folders:
        for label_id, label in enumerate(CATALOG_CLASS_NAMES):
            for path in sorted((raw_dir / label).glob("*.jpg")):
                if path.is_file():
                    records.append(CatalogRecord(path.relative_to(raw_dir).as_posix(), label, label_id))
    if not records:
        raise ValueError(
            f"No catalog JPEGs found in {raw_dir}. Add the class folders or styles.csv with images/."
        )
    return records


def split_catalog_records(records: list[CatalogRecord]) -> list[CatalogRecord]:
    """Apply the original seeded, per-class 70/15/15 split."""
    rng = random.Random(SEED)
    result = []
    for label in CATALOG_CLASS_NAMES:
        group = [record for record in records if record.label == label]
        if len(group) < 3:
            raise ValueError(f"{label!r} needs at least three matched photos; found {len(group)}.")
        rng.shuffle(group)
        holdout = max(1, round(len(group) * 0.15))
        for split, part in zip(SPLITS, (group[2 * holdout:], group[holdout:2 * holdout], group[:holdout])):
            result.extend(CatalogRecord(
                record.path, record.label, record.label_id, split, record.article_type,
            ) for record in part)
    return result


def validate_manifest(records: list[CatalogRecord], raw_dir: Path) -> None:
    """Check class coverage, label IDs, path safety, and photo uniqueness."""
    paths = set()
    coverage = set()
    root = raw_dir.resolve()
    for record in records:
        if record.split not in SPLITS or record.label not in CATALOG_CLASS_NAMES:
            raise ValueError(f"Unknown split or class for {record.path!r}.")
        if record.label_id != CATALOG_CLASS_NAMES.index(record.label):
            raise ValueError(f"Incorrect class ID for {record.path!r}.")
        relative = Path(record.path)
        path = (root / relative).resolve()
        if relative.anchor or ".." in relative.parts or not path.is_relative_to(root):
            raise ValueError(f"Invalid relative image path: {record.path!r}.")
        if path in paths or not path.is_file():
            raise ValueError(f"Duplicate or missing catalog photo: {record.path!r}.")
        paths.add(path)
        coverage.add((record.label, record.split))
    if coverage != {(label, split) for label in CATALOG_CLASS_NAMES for split in SPLITS}:
        raise ValueError("Each split must contain all six catalog classes.")


def load_manifest(manifest: Path = CATALOG_MANIFEST, raw_dir: Path = RAW_DIR) -> list[CatalogRecord]:
    """Load saved rows without reassigning any train or test photos."""
    with manifest.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid manifest columns in {manifest.name}.")
        records = [CatalogRecord(
            row["path"], row["label"], int(row["label_id"]), row["split"], row["article_type"],
        ) for row in reader]
    validate_manifest(records, raw_dir)
    return records


def prepare_manifest(manifest: Path = CATALOG_MANIFEST, raw_dir: Path = RAW_DIR) -> list[CatalogRecord]:
    """Create the split once, or validate and reuse the saved manifest."""
    if manifest.exists():
        return load_manifest(manifest, raw_dir)
    records = split_catalog_records(catalog_records(raw_dir))
    validate_manifest(records, raw_dir)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with manifest.open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            writer.writerows((r.path, r.label, r.label_id, r.split, r.article_type) for r in records)
    except FileExistsError:
        return load_manifest(manifest, raw_dir)
    return records


def manifest_fingerprint(manifest: Path = CATALOG_MANIFEST) -> str:
    """Return the saved split identity for model metadata."""
    return sha256(manifest.read_bytes()).hexdigest()


def catalog_dataset(
    records: list[CatalogRecord], *, training: bool = False, raw_dir: Path = RAW_DIR,
    image_size: tuple[int, int] = IMAGE_SIZE, batch_size: int = BATCH_SIZE,
):
    """Decode and resize RGB JPEGs, leaving scaling to the model pipeline."""
    import tensorflow as tf

    def decode(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        return tf.image.resize(image, image_size), label

    paths = [str(raw_dir / record.path) for record in records]
    labels = tf.constant([record.label_id for record in records], dtype=tf.int32)
    dataset = tf.data.Dataset.from_tensor_slices((tf.constant(paths, dtype=tf.string), labels))
    if training:
        dataset = dataset.shuffle(min(len(records), 5000), seed=SEED)
    return dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def fashion_datasets():
    """Load Fashion-MNIST with the original last-10% validation split."""
    import tensorflow as tf

    (images, labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()
    boundary = int(len(images) * 0.9)

    def dataset(samples, targets, training: bool = False) -> tf.data.Dataset:
        source = tf.data.Dataset.from_tensor_slices((samples[..., None], targets))
        if training:
            source = source.shuffle(len(samples), seed=SEED)
        return source.batch(FASHION_BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    return (
        dataset(images[:boundary], labels[:boundary], training=True),
        dataset(images[boundary:], labels[boundary:]),
        dataset(test_images, test_labels),
    )


def main() -> None:
    """Prepare the catalog manifest from the project root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        records = prepare_manifest()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Catalog split failed: {error}\n")
    counts = Counter(record.split for record in records)
    print(f"Manifest: {CATALOG_MANIFEST}")
    print("Split counts:", ", ".join(f"{split}={counts[split]}" for split in SPLITS))
    print(f"Split fingerprint: {manifest_fingerprint()}")


if __name__ == "__main__":
    main()
