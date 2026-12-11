"""TensorFlow input pipelines for age-only training and evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import tensorflow as tf


def _read_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_agedb_validation_rows(manifest_path: Path) -> list[dict[str, str]]:
    """Retain validation records only; do not materialize held-out labels."""
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "subject_id", "age", "split"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"AgeDB manifest must contain columns: {sorted(required)}")
        validation_rows: list[dict[str, str]] = []
        for row in reader:
            if row["split"].strip() != "validation":
                continue
            validation_rows.append({
                "filename": row["filename"],
                "subject_id": row["subject_id"],
                "age": row["age"],
                "split": row["split"],
            })
        return validation_rows


def _make_dataset(
    paths: list[str],
    ages: list[float],
    image_size: int,
    batch_size: int,
    training: bool,
    seed: int,
    sample_weights: list[float] | None = None,
) -> tf.data.Dataset:
    if sample_weights is not None and len(sample_weights) != len(paths):
        raise ValueError("Sample weights must align with image paths.")
    components = (paths, ages) if sample_weights is None else (paths, ages, sample_weights)
    dataset = tf.data.Dataset.from_tensor_slices(components)
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True
        )

    def load_image(
        path: tf.Tensor, age: tf.Tensor, sample_weight: tf.Tensor | None = None
    ) -> tuple[tf.Tensor, tf.Tensor] | tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_jpeg(image_bytes, channels=3)
        image = tf.image.resize(image, (image_size, image_size), antialias=True)
        if training:
            image = tf.image.random_flip_left_right(image, seed=seed)
            image = tf.image.random_brightness(image, max_delta=12.0, seed=seed)
            image = tf.image.random_contrast(image, lower=0.9, upper=1.1, seed=seed)
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        if sample_weight is None:
            return image, tf.cast(age, tf.float32)
        return image, tf.cast(age, tf.float32), tf.cast(sample_weight, tf.float32)

    options = tf.data.Options()
    options.deterministic = not training
    dataset = dataset.with_options(options)
    dataset = dataset.map(load_image, num_parallel_calls=2, deterministic=not training)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    return dataset.prefetch(1)


def load_utkface_dataset(
    image_root: Path,
    manifest_path: Path,
    image_size: int,
    batch_size: int,
    seed: int,
    age_bin_weight_power: float = 0.0,
) -> tuple[tf.data.Dataset, int]:
    rows = _read_manifest_rows(manifest_path)
    if not rows:
        raise ValueError(f"UTKFace manifest is empty: {manifest_path}")
    paths: list[str] = []
    ages: list[float] = []
    for row in rows:
        path = image_root / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"UTKFace image referenced by manifest is missing: {path}")
        paths.append(str(path))
        ages.append(float(row["age"]))
    if not 0.0 <= age_bin_weight_power <= 1.0:
        raise ValueError("age_bin_weight_power must be between 0 and 1.")
    sample_weights: list[float] | None = None
    if age_bin_weight_power > 0.0:
        bounds = ((0, 12), (13, 19), (20, 39), (40, 59), (60, 120))
        labels = [next(i for i, (lo, hi) in enumerate(bounds) if lo <= age <= hi) for age in ages]
        counts = [labels.count(i) for i in range(len(bounds))]
        if any(count == 0 for count in counts):
            raise ValueError("Every predefined age band must be represented for weighting.")
        mean_count = len(ages) / len(bounds)
        raw_weights = [(mean_count / counts[label]) ** age_bin_weight_power for label in labels]
        normalizer = sum(raw_weights) / len(raw_weights)
        sample_weights = [weight / normalizer for weight in raw_weights]
    return _make_dataset(
        paths, ages, image_size, batch_size, True, seed, sample_weights
    ), len(rows)


def load_agedb_validation_dataset(
    image_root: Path,
    manifest_path: Path,
    image_size: int,
    batch_size: int,
) -> tuple[tf.data.Dataset, list[dict[str, str]]]:
    rows = _read_agedb_validation_rows(manifest_path)
    if not rows:
        raise ValueError(f"AgeDB validation split is empty in manifest: {manifest_path}")
    paths: list[str] = []
    ages: list[float] = []
    for row in rows:
        path = image_root / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"AgeDB image referenced by manifest is missing: {path}")
        paths.append(str(path))
        ages.append(float(row["age"]))
    dataset = _make_dataset(paths, ages, image_size, batch_size, False, seed=0)
    return dataset, rows
