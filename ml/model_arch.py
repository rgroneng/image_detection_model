"""ARTPEC-9 DLPU-optimized Keras model architectures for pool snow/ice classification."""

from __future__ import annotations

import tensorflow as tf

from ml.config import CLASSES, INPUT_CHANNELS, INPUT_HEIGHT, INPUT_WIDTH


def build_mobilenetv2_artpec9(
    num_classes: int = len(CLASSES),
    input_shape: tuple[int, int, int] = (INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS),
    alpha: float = 1.0,
    weights: str | None = "imagenet",
    dropout: float = 0.2,
    batch_size: int | None = None,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a MobileNetV2 classifier using only ARTPEC-9 DLPU-native head ops.

    Expects float32 inputs normalized to [-1.0, 1.0]. When quantized to uint8,
    TFLite folds the [-1.0, 1.0] scale/zero-point directly into the input tensor
    so raw [0..255] camera RGB pixels can be fed without an in-graph Rescaling op.
    """
    inputs = tf.keras.Input(shape=input_shape, batch_size=batch_size, name="images")
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
        alpha=alpha,
    )
    x = backbone(inputs)
    # 7x7 spatial map -> 1x1 via AveragePooling2D (natively accelerated on ARTPEC-9 DLPU)
    x = tf.keras.layers.AveragePooling2D(
        pool_size=(7, 7), strides=(1, 1), padding="valid", name="artpec9_avg_pool"
    )(x)
    x = tf.keras.layers.Dropout(dropout, name="head_dropout")(x)
    x = tf.keras.layers.Conv2D(
        num_classes, kernel_size=(1, 1), padding="valid", name="logits_conv1x1"
    )(x)
    x = tf.keras.layers.Reshape((num_classes,), name="logits_flat")(x)
    outputs = tf.keras.layers.Activation("softmax", name="probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="pool_mobilenetv2_artpec9")
    return model, backbone


def build_pool_convnet_artpec9(
    num_classes: int = len(CLASSES),
    input_shape: tuple[int, int, int] = (INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS),
    dropout: float = 0.25,
    batch_size: int | None = None,
) -> tuple[tf.keras.Model, None]:
    """Build a compact scratch CNN following Axis ARTPEC-9 DLPU optimization tips.

    Uses standard 3x3 Conv2D with stride 2, ReLU (optimal for DLPU zero-skipping),
    channel counts divisible by 16, and 7x7 AveragePooling2D.
    """
    inputs = tf.keras.Input(shape=input_shape, batch_size=batch_size, name="images")
    x = inputs
    for idx, filters in enumerate((16, 32, 64, 96, 128), start=1):
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding="same",
            use_bias=False,
            name=f"conv_block{idx}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_block{idx}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_block{idx}")(x)

    x = tf.keras.layers.AveragePooling2D(
        pool_size=(7, 7), strides=(1, 1), padding="valid", name="artpec9_avg_pool"
    )(x)
    x = tf.keras.layers.Dropout(dropout, name="head_dropout")(x)
    x = tf.keras.layers.Conv2D(
        num_classes, kernel_size=(1, 1), padding="valid", name="logits_conv1x1"
    )(x)
    x = tf.keras.layers.Reshape((num_classes,), name="logits_flat")(x)
    outputs = tf.keras.layers.Activation("softmax", name="probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="pool_convnet_artpec9")
    return model, None


def build_model(
    backbone: str = "mobilenet_v2",
    num_classes: int = len(CLASSES),
    alpha: float = 1.0,
    weights: str | None = "imagenet",
    dropout: float = 0.2,
    batch_size: int | None = None,
) -> tuple[tf.keras.Model, tf.keras.Model | None]:
    """Construct the requested model architecture."""
    if backbone == "mobilenet_v2":
        return build_mobilenetv2_artpec9(
            num_classes=num_classes,
            alpha=alpha,
            weights=weights,
            dropout=dropout,
            batch_size=batch_size,
        )
    if backbone == "pool_convnet":
        return build_pool_convnet_artpec9(
            num_classes=num_classes, dropout=dropout, batch_size=batch_size
        )
    raise ValueError(f"Unsupported backbone {backbone!r}; choose 'mobilenet_v2' or 'pool_convnet'")
