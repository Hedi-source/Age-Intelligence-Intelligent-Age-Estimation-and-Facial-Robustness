"""Lightweight MobileNetV2 age-regression baseline."""

from __future__ import annotations

import tensorflow as tf


def build_mobilenet_age_model(
    image_size: int = 160,
    dropout: float = 0.25,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a scalar age regressor and return it with its feature backbone."""
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="face_rgb")
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights=weights,
        pooling="avg",
    )
    backbone.trainable = False
    features = backbone(inputs, training=False)
    features = tf.keras.layers.Dropout(dropout, name="head_dropout")(features)
    age_years = tf.keras.layers.Dense(1, name="age_years")(features)
    model = tf.keras.Model(inputs, age_years, name="mobilenetv2_age_regressor")
    return model, backbone


def unfreeze_tail(backbone: tf.keras.Model, layers_to_unfreeze: int) -> int:
    """Unfreeze only the tail of the backbone; keep BatchNorm frozen."""
    if layers_to_unfreeze < 1:
        raise ValueError("layers_to_unfreeze must be positive")
    backbone.trainable = True
    boundary = max(0, len(backbone.layers) - layers_to_unfreeze)
    trainable_count = 0
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= boundary and not isinstance(
            layer, tf.keras.layers.BatchNormalization
        )
        trainable_count += int(layer.trainable)
    return trainable_count


def compile_age_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.Huber(delta=5.0),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
    )
