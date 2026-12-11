"""CORAL-style rank-consistent ordinal age model."""

from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="AgeIntelligence")
class CoralOrdinalHead(tf.keras.layers.Layer):
    """One shared image score plus monotonically ordered age thresholds."""

    def __init__(self, num_thresholds: int = 120, **kwargs: object) -> None:
        super().__init__(**kwargs)
        if num_thresholds < 2:
            raise ValueError("num_thresholds must be at least 2")
        self.num_thresholds = num_thresholds

    def build(self, input_shape: tf.TensorShape) -> None:
        feature_count = int(input_shape[-1])
        self.rank_kernel = self.add_weight(
            name="rank_kernel",
            shape=(feature_count, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.base_bias = self.add_weight(
            name="base_bias",
            shape=(),
            initializer=tf.keras.initializers.Constant(4.0),
            trainable=True,
        )
        self.raw_threshold_steps = self.add_weight(
            name="raw_threshold_steps",
            shape=(self.num_thresholds - 1,),
            initializer=tf.keras.initializers.Constant(-2.5),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, features: tf.Tensor) -> tf.Tensor:
        shared_score = tf.linalg.matmul(features, self.rank_kernel)
        positive_steps = tf.nn.softplus(self.raw_threshold_steps)
        bias_offsets = tf.concat(
            [tf.zeros((1,), dtype=features.dtype), tf.cumsum(positive_steps)], axis=0
        )
        ordered_biases = tf.cast(self.base_bias, features.dtype) - bias_offsets
        return shared_score + ordered_biases[tf.newaxis, :]

    def get_config(self) -> dict[str, object]:
        config = super().get_config()
        config.update({"num_thresholds": self.num_thresholds})
        return config


@tf.keras.utils.register_keras_serializable(package="AgeIntelligence")
class CoralBinaryCrossentropy(tf.keras.losses.Loss):
    """Binary cross-entropy over targets age > k for every integer threshold k."""

    def __init__(
        self,
        num_thresholds: int = 120,
        name: str = "coral_binary_crossentropy",
        **kwargs: object,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_thresholds = num_thresholds

    def call(self, y_true: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
        true_ages = tf.reshape(tf.cast(y_true, tf.float32), (-1, 1))
        thresholds = tf.cast(tf.range(self.num_thresholds)[tf.newaxis, :], tf.float32)
        ordinal_targets = tf.cast(true_ages > thresholds, logits.dtype)
        losses = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=ordinal_targets, logits=logits
        )
        return tf.reduce_mean(losses, axis=-1)

    def get_config(self) -> dict[str, object]:
        config = super().get_config()
        config.update({"num_thresholds": self.num_thresholds})
        return config


@tf.keras.utils.register_keras_serializable(package="AgeIntelligence")
class CoralMedianAbsoluteError(tf.keras.metrics.Metric):
    """MAE using the ordinal median estimate, matching CORAL rank decoding."""

    def __init__(self, num_thresholds: int = 120, name: str = "mae", **kwargs: object) -> None:
        super().__init__(name=name, **kwargs)
        self.num_thresholds = num_thresholds
        self.total_absolute_error = self.add_weight(name="absolute_error", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(
        self, y_true: tf.Tensor, logits: tf.Tensor, sample_weight: tf.Tensor | None = None
    ) -> None:
        probabilities = tf.math.sigmoid(logits)
        predicted_age = tf.reduce_sum(
            tf.cast(probabilities > 0.5, tf.float32), axis=-1
        )
        true_ages = tf.reshape(tf.cast(y_true, tf.float32), (-1,))
        errors = tf.abs(true_ages - predicted_age)
        if sample_weight is not None:
            weights = tf.cast(tf.reshape(sample_weight, (-1,)), errors.dtype)
            errors *= weights
            denominator = tf.reduce_sum(weights)
        else:
            denominator = tf.cast(tf.size(errors), errors.dtype)
        self.total_absolute_error.assign_add(tf.reduce_sum(errors))
        self.count.assign_add(denominator)

    def result(self) -> tf.Tensor:
        return tf.math.divide_no_nan(self.total_absolute_error, self.count)

    def reset_state(self) -> None:
        self.total_absolute_error.assign(0.0)
        self.count.assign(0.0)

    def get_config(self) -> dict[str, object]:
        config = super().get_config()
        config.update({"num_thresholds": self.num_thresholds})
        return config


@tf.keras.utils.register_keras_serializable(package="AgeIntelligence")
class CoralExpectedAbsoluteError(tf.keras.metrics.Metric):
    """MAE for the PMF mean; for integer ages E[age] = sum_k P(age > k)."""

    def __init__(self, num_thresholds: int = 120, name: str = "expected_mae", **kwargs: object) -> None:
        super().__init__(name=name, **kwargs)
        self.num_thresholds = num_thresholds
        self.total_absolute_error = self.add_weight(name="absolute_error", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(
        self, y_true: tf.Tensor, logits: tf.Tensor, sample_weight: tf.Tensor | None = None
    ) -> None:
        expected_age = tf.reduce_sum(tf.math.sigmoid(logits), axis=-1)
        true_ages = tf.reshape(tf.cast(y_true, tf.float32), (-1,))
        errors = tf.abs(true_ages - expected_age)
        if sample_weight is not None:
            weights = tf.cast(tf.reshape(sample_weight, (-1,)), errors.dtype)
            errors *= weights
            denominator = tf.reduce_sum(weights)
        else:
            denominator = tf.cast(tf.size(errors), errors.dtype)
        self.total_absolute_error.assign_add(tf.reduce_sum(errors))
        self.count.assign_add(denominator)

    def result(self) -> tf.Tensor:
        return tf.math.divide_no_nan(self.total_absolute_error, self.count)

    def reset_state(self) -> None:
        self.total_absolute_error.assign(0.0)
        self.count.assign(0.0)

    def get_config(self) -> dict[str, object]:
        config = super().get_config()
        config.update({"num_thresholds": self.num_thresholds})
        return config


def build_coral_age_model(
    image_size: int = 128,
    num_thresholds: int = 120,
    dropout: float = 0.25,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="face_rgb")
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights=weights,
        pooling="avg",
    )
    backbone.trainable = False
    features = backbone(inputs, training=False)
    features = tf.keras.layers.Dropout(dropout, name="ordinal_head_dropout")(features)
    logits = CoralOrdinalHead(num_thresholds, name="coral_age_logits")(features)
    model = tf.keras.Model(inputs, logits, name="mobilenetv2_coral_age")
    return model, backbone


def compile_coral_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=CoralBinaryCrossentropy(num_thresholds=120),
        metrics=[
            CoralMedianAbsoluteError(num_thresholds=120, name="mae"),
            CoralExpectedAbsoluteError(num_thresholds=120, name="expected_mae"),
        ],
    )
