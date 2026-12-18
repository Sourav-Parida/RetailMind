"""Generate Grad-CAM heatmaps and RGB overlays for Keras classifiers."""

import numpy as np
from PIL import Image
import tensorflow as tf
from matplotlib import colormaps

CONVOLUTION_LAYERS = (
    tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D,
    tf.keras.layers.DepthwiseConv2D, tf.keras.layers.Conv2DTranspose,
)


def _feature_layer(model: tf.keras.Model) -> tf.keras.layers.Layer:
    """Locate the last spatial activation in a convolutional block."""
    for index in range(len(model.layers) - 1, -1, -1):
        layer = model.layers[index]
        if isinstance(layer, CONVOLUTION_LAYERS):
            # ResNet's final residual activation follows its last convolution.
            following = model.layers[index + 1:]
            if following and isinstance(following[-1], tf.keras.layers.Activation):
                if len(following[-1].output.shape) == 4:
                    return following[-1]
            return layer
    raise ValueError(f"No 2D convolutional layer found in {model.name!r}.")


def grad_cam(
    model: tf.keras.Model, inputs: tf.Tensor, display_image: Image.Image, class_index: int | None = None,
) -> tuple[np.ndarray, Image.Image]:
    """Return a normalized heatmap and overlay for one preprocessed image."""
    if len(inputs.shape) != 4 or inputs.shape[0] != 1:
        raise ValueError("Grad-CAM expects a batch of exactly one image.")
    backbone = next((
        layer for layer in reversed(model.layers)
        if isinstance(layer, tf.keras.Model)
        and any(isinstance(inner, CONVOLUTION_LAYERS) for inner in layer.layers)
    ), None)
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        if backbone is None:
            feature = _feature_layer(model)
            feature_model = tf.keras.Model(model.inputs, [feature.output, model.outputs[0]])
            activations, predictions = feature_model([inputs], training=False)
        else:
            feature = _feature_layer(backbone)
            feature_model = tf.keras.Model(backbone.inputs, [feature.output, backbone.outputs[0]])
            backbone_index = model.layers.index(backbone)
            backbone_input = inputs
            for layer in model.layers[:backbone_index]:
                if not isinstance(layer, tf.keras.layers.InputLayer):
                    backbone_input = layer(backbone_input, training=False)
            activations, predictions = feature_model([backbone_input], training=False)
            for layer in model.layers[backbone_index + 1:]:
                predictions = layer(predictions, training=False)

        target = int(tf.argmax(predictions[0])) if class_index is None else class_index
        score = predictions[0, target]
    gradients = tape.gradient(score, activations)
    if gradients is None:
        raise ValueError("The last convolutional activation is disconnected from the model prediction.")
    weights = tf.reduce_mean(gradients[0], axis=(0, 1))
    heatmap = tf.nn.relu(tf.reduce_sum(activations[0] * weights, axis=-1))
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap))
    rgb = display_image.convert("RGB")
    resized = tf.image.resize(heatmap[..., None], (rgb.height, rgb.width))[..., 0].numpy()
    colors = colormaps["turbo"](resized, bytes=True)[..., :3].astype(np.float32)
    alpha = 0.55 * resized[..., None]
    overlay = np.uint8(np.rint(np.asarray(rgb) * (1 - alpha) + colors * alpha))
    return resized, Image.fromarray(overlay)
