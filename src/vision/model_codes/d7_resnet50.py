"""Day 7 ImageNet ResNet50 transfer learning for the catalog."""

import tensorflow as tf

from ..config import IMAGE_SIZE, SEED
from .d6_cnn import BestValidationWeights

HEAD_EPOCHS = 5
FINE_TUNE_EPOCHS = 3
PATIENCE = 2
HEAD_RATE = 1e-3
FINE_TUNE_RATE = 1e-5


def transfer_dataset(dataset: tf.data.Dataset, training: bool = False) -> tf.data.Dataset:
    """Apply the original ImageNet preprocessing and training-only flip."""
    flip = tf.keras.layers.RandomFlip("horizontal", seed=SEED)

    def preprocess(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        if training:
            images = flip(images, training=True)
        return tf.keras.applications.resnet50.preprocess_input(images), labels

    return dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def build_transfer_model(class_count: int, weights: str | None = "imagenet") -> tuple[tf.keras.Model, tf.keras.Model]:
    """Attach the original six-category head to the frozen backbone."""
    backbone = tf.keras.applications.ResNet50(include_top=False, weights=weights, input_shape=(*IMAGE_SIZE, 3))
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(features)
    return tf.keras.Model(inputs, outputs, name="retailmind_resnet50"), backbone


def fit_transfer(
    train: tf.data.Dataset, validation: tf.data.Dataset, class_count: int,
) -> tuple[tf.keras.Model, dict[str, int | float | str]]:
    """Train both stages and restore the best validation-accuracy weights."""
    model, backbone = build_transfer_model(class_count)
    best = BestValidationWeights()

    def fit(epochs: int, rate: float) -> tf.keras.callbacks.History:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"],
        )
        return model.fit(
            train, validation_data=validation, epochs=epochs, verbose=1, shuffle=False,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=PATIENCE, restore_best_weights=True,
                ),
                best,
            ],
        )

    print("\nResNet50 stage 1/2: train the classifier head\n", flush=True)
    head = fit(HEAD_EPOCHS, HEAD_RATE)
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = layer.name.startswith("conv5_") and not isinstance(layer, tf.keras.layers.BatchNormalization)
    print("\nResNet50 stage 2/2: fine-tune the final convolutional block\n", flush=True)
    fine = fit(FINE_TUNE_EPOCHS, FINE_TUNE_RATE)
    best.restore(model)
    return model, {
        "head_epochs": len(head.epoch), "fine_tune_epochs": len(fine.epoch),
        "max_head_epochs": HEAD_EPOCHS, "max_fine_tune_epochs": FINE_TUNE_EPOCHS,
        "head_learning_rate": HEAD_RATE, "fine_tune_learning_rate": FINE_TUNE_RATE,
        "backbone_weights": "imagenet",
    }
