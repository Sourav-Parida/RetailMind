"""Day 6 CNNs for grayscale Fashion-MNIST and RGB catalog images."""

from numpy import ndarray
import tensorflow as tf

from ..config import FASHION_IMAGE_SIZE, IMAGE_SIZE

FASHION_EPOCHS = 10
CATALOG_EPOCHS = 12
FASHION_PATIENCE = 2
CATALOG_PATIENCE = 3
LEARNING_RATE = 1e-3


class BestValidationWeights(tf.keras.callbacks.Callback):
    """Keep the highest validation-accuracy weights in memory."""

    def __init__(self) -> None:
        super().__init__()
        self.best_score = -float("inf")
        self.weights: list[ndarray] | None = None

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        score = (logs or {}).get("val_accuracy")
        if score is not None and score > self.best_score:
            self.best_score = score
            self.weights = self.model.get_weights()

    def restore(self, model: tf.keras.Model) -> None:
        """Restore the best epoch, including across multiple fit calls."""
        if self.weights is None:
            raise ValueError("No valid validation accuracy was recorded.")
        model.set_weights(self.weights)


def build_fashion_mnist_model() -> tf.keras.Model:
    """Build the original Fashion-MNIST prototype."""
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=(*FASHION_IMAGE_SIZE, 1)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Dropout(0.20),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.30),
        layers.Dense(10, activation="softmax"),
    ], name="fashion_mnist_cnn")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_catalog_model(number_of_classes: int) -> tf.keras.Model:
    """Build the original catalog CNN and its training-only augmentation."""
    layers = tf.keras.layers
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
    ], name="image_augmentation")
    model = tf.keras.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        augmentation,
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.20),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.30),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.40),
        layers.Dense(number_of_classes, activation="softmax"),
    ], name="catalog_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"],
    )
    return model


def fit_fashion_mnist(
    train: tf.data.Dataset, validation: tf.data.Dataset,
) -> tuple[tf.keras.Model, int]:
    """Restore the lowest validation-loss weights before saving."""
    model = build_fashion_mnist_model()
    history = model.fit(
        train, validation_data=validation, epochs=FASHION_EPOCHS, verbose=1, shuffle=False,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=FASHION_PATIENCE, restore_best_weights=True,
        )],
    )
    return model, len(history.epoch)


def fit_catalog(
    train: tf.data.Dataset, validation: tf.data.Dataset, class_count: int,
) -> tuple[tf.keras.Model, int]:
    """Restore the model weights with the highest validation accuracy."""
    model = build_catalog_model(class_count)
    best = BestValidationWeights()
    history = model.fit(
        train, validation_data=validation, epochs=CATALOG_EPOCHS, verbose=1, shuffle=False,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=CATALOG_PATIENCE, restore_best_weights=True,
            ),
            best,
        ],
    )
    best.restore(model)
    return model, len(history.epoch)
