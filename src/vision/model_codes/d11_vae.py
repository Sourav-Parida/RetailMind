"""Day 11 candidate generation for the rare Free Items category."""

from datetime import datetime, timezone
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from ..config import GENERATED_DIR, REPORT_DIR, SEED, VAE_IMAGE_SIZE
from ..data import CatalogRecord, catalog_dataset, load_manifest, manifest_fingerprint
from . import FREE_ITEMS_VAE, write_json

TARGET_CATEGORY = "Free Items"
ARTICLE_TYPE = "Free Gifts"
LATENT_DIMENSION = 32
EPOCHS = 100
BATCH_SIZE = 8
PATIENCE = 15
CANDIDATE_COUNT = 64


class VariationalAutoencoder(tf.keras.Model):
    """Optimize the original reconstruction and KL losses."""
    def __init__(self, encoder: tf.keras.Model, decoder: tf.keras.Model, **kwargs) -> None:
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(
            name="reconstruction_loss"
        )
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self) -> list[tf.keras.metrics.Mean]:
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        mean, log_variance = self.encoder(inputs, training=training)
        latent = mean + tf.exp(0.5 * log_variance) * tf.random.normal(
            tf.shape(mean)
        )
        return self.decoder(latent, training=training)

    def _compute_vae_losses(self, images: tf.Tensor, training: bool) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        mean, log_variance = self.encoder(images, training=training)
        latent = mean + tf.exp(0.5 * log_variance) * tf.random.normal(
            tf.shape(mean)
        )
        reconstructions = self.decoder(latent, training=training)
        pixel_loss = tf.keras.losses.binary_crossentropy(
            images, reconstructions
        )
        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(pixel_loss, axis=(1, 2))
        )
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1 + log_variance - tf.square(mean) - tf.exp(log_variance),
                axis=1,
            )
        )
        return reconstruction_loss + kl_loss, reconstruction_loss, kl_loss

    def train_step(self, data: tf.Tensor) -> dict[str, tf.Tensor]:
        images = data[0] if isinstance(data, tuple) else data
        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self._compute_vae_losses(
                images, training=True
            )
        gradients = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(gradients, self.trainable_variables)
        )
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data: tf.Tensor) -> dict[str, tf.Tensor]:
        images = data[0] if isinstance(data, tuple) else data
        total_loss, reconstruction_loss, kl_loss = self._compute_vae_losses(
            images, training=False
        )
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {metric.name: metric.result() for metric in self.metrics}


def build_vae() -> VariationalAutoencoder:
    """Build the original 32-dimensional convolutional VAE."""
    encoder_input = tf.keras.Input(shape=(*VAE_IMAGE_SIZE, 3))
    encoded = tf.keras.layers.Conv2D(
        32, 3, strides=2, padding="same", activation="relu"
    )(encoder_input)
    encoded = tf.keras.layers.Conv2D(
        64, 3, strides=2, padding="same", activation="relu"
    )(encoded)
    encoded = tf.keras.layers.Conv2D(
        128, 3, strides=2, padding="same", activation="relu"
    )(encoded)
    encoded = tf.keras.layers.Flatten()(encoded)
    encoded = tf.keras.layers.Dense(128, activation="relu")(encoded)
    latent_mean = tf.keras.layers.Dense(LATENT_DIMENSION, name="latent_mean")(
        encoded
    )
    latent_log_variance = tf.keras.layers.Dense(
        LATENT_DIMENSION, name="latent_log_variance"
    )(encoded)
    encoder = tf.keras.Model(
        encoder_input, [latent_mean, latent_log_variance], name="vae_encoder"
    )

    decoder_input = tf.keras.Input(shape=(LATENT_DIMENSION,))
    decoded = tf.keras.layers.Dense(8 * 8 * 128, activation="relu")(
        decoder_input
    )
    decoded = tf.keras.layers.Reshape((8, 8, 128))(decoded)
    decoded = tf.keras.layers.Conv2DTranspose(
        128, 3, strides=2, padding="same", activation="relu"
    )(decoded)
    decoded = tf.keras.layers.Conv2DTranspose(
        64, 3, strides=2, padding="same", activation="relu"
    )(decoded)
    decoded = tf.keras.layers.Conv2DTranspose(
        32, 3, strides=2, padding="same", activation="relu"
    )(decoded)
    decoder_output = tf.keras.layers.Conv2D(
        3, 3, padding="same", activation="sigmoid"
    )(decoded)
    decoder = tf.keras.Model(decoder_input, decoder_output, name="vae_decoder")
    vae = VariationalAutoencoder(encoder, decoder, name="free_items_vae")
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))
    return vae


def train_and_generate(output: Path) -> None:
    """Train only on the rare training subset and save unapproved candidates."""
    records = [
        row for row in load_manifest()
        if row.label == TARGET_CATEGORY and row.article_type == ARTICLE_TYPE
    ]
    train = [row for row in records if row.split == "train"]
    validation = [row for row in records if row.split == "validation"]
    if len(train) < 8 or not validation:
        raise ValueError("The VAE needs at least eight training and one validation Free Gifts photos. Check styles.csv.")

    def images(rows: list[CatalogRecord], training: bool = False) -> tf.data.Dataset:
        dataset = catalog_dataset(rows, training=training, image_size=VAE_IMAGE_SIZE, batch_size=BATCH_SIZE)
        return dataset.map(lambda pixels, _: pixels / 255.0, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    training = images(train, training=True)
    vae = build_vae()
    history = vae.fit(
        training, validation_data=images(validation), epochs=EPOCHS, verbose=1, shuffle=False,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True,
        )],
    )

    pixels = tf.concat(list(images(train)), axis=0)
    means, log_variances = vae.encoder(pixels, training=False)
    count = CANDIDATE_COUNT
    rng = tf.random.Generator.from_seed(SEED)
    indices = rng.uniform((count,), maxval=len(train), dtype=tf.int32)
    centers = tf.gather(means, indices)
    spread = tf.exp(0.5 * tf.gather(log_variances, indices))
    latents = centers + 0.12 * spread * rng.normal((count, LATENT_DIMENSION))
    candidates = np.rint(np.clip(vae.decoder(latents, training=False).numpy(), 0, 1) * 255).astype(np.uint8)

    timestamp = datetime.now(timezone.utc)
    candidate_dir = GENERATED_DIR / timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    candidate_dir.mkdir(parents=True)
    report_dir = REPORT_DIR / "vae"
    report_dir.mkdir(parents=True, exist_ok=True)
    height, width = VAE_IMAGE_SIZE
    grid = Image.new("RGB", (8 * width, ceil(count / 8) * height))
    for index, candidate in enumerate(candidates):
        image = Image.fromarray(candidate)
        image.save(candidate_dir / f"candidate_{index + 1:03d}.jpg")
        grid.paste(image, ((index % 8) * width, (index // 8) * height))
    grid.save(report_dir / "sample_grid.png")

    metadata = {
        "name": FREE_ITEMS_VAE, "dataset": "fashion_product_master_category",
        "data_id": manifest_fingerprint(), "image_size": VAE_IMAGE_SIZE,
        "class_names": [TARGET_CATEGORY], "train_date": timestamp.isoformat(),
        "tensorflow_version": tf.__version__, "keras_version": tf.keras.__version__,
        "metrics": {key: float(values[-1]) for key, values in history.history.items()},
        "params": {
            "epochs": len(history.epoch), "max_epochs": EPOCHS, "seed": SEED,
            "batch_size": BATCH_SIZE, "latent_dimension": LATENT_DIMENSION,
            "learning_rate": 1e-3, "patience": PATIENCE, "article_type": ARTICLE_TYPE,
            "train_count": len(train), "validation_count": len(validation),
        },
        "candidates_generated": count, "approved": 0, "classifier_augmentation_comparison": "not run",
    }
    vae.encoder.save(output / "encoder.keras")
    vae.decoder.save(output / "decoder.keras")
    write_json(output / "metadata.json", metadata)

    (report_dir / "review_notes.md").write_text(
        "# Day 11 VAE candidate review\n\n"
        "The original Day 11 candidates were blurry; none were approved. "
        "New candidates shown here are unreviewed and not approved for training.\n\n"
        f"- Candidates generated in this run: {count}\n"
        "- Approved: 0\n"
        "- Classifier augmentation comparison: not run\n"
        "- Improvement measured: none\n",
        encoding="utf-8",
    )
    print(f"Generated {count} unapproved VAE candidates in {candidate_dir}")
