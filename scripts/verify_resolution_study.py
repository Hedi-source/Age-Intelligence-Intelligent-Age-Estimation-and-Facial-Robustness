"""Lightweight transfer/serialization verification using synthetic images only."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.resolution_study_support import (
    INPUT_HASHES, PROTOCOL, sha256_file, transfer_reference, weight_digest, write_json,
)


def verify() -> dict:
    import tensorflow as tf
    from age_intelligence.models.coral_age import compile_coral_model
    from age_intelligence.models.mobilenet_age import unfreeze_tail
    from age_intelligence.evaluation.interval_calibration import ordinal_age_distribution

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(PROTOCOL["seed"])
    path = ROOT / "artifacts/seed_comparison/coral_seed_43/best_model.keras"
    if sha256_file(path) != INPUT_HASHES["model"]:
        raise ValueError("Reference checkpoint hash differs from the frozen protocol.")
    start = time.monotonic()
    reference = tf.keras.models.load_model(path, compile=False)
    rng = np.random.default_rng(2026)
    native = tf.constant(rng.uniform(0, 255, (2, 200, 200, 3)), dtype=tf.float32)
    original_input = tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.image.resize(native, (128, 128), antialias=True)
    )
    baseline = reference(original_input, training=False).numpy()
    rows, initial_digests, trainable_contracts = [], [], []
    for size in PROTOCOL["sizes"]:
        tf.keras.utils.set_random_seed(PROTOCOL["seed"])
        model, backbone = transfer_reference(reference, size)
        initial = weight_digest(model)
        initial_digests.append(initial)
        pixels = tf.keras.applications.mobilenet_v2.preprocess_input(
            tf.image.resize(native, (size, size), antialias=True)
        )
        outputs = model(pixels, training=False).numpy()
        if outputs.shape != (2, 120):
            raise AssertionError("Ordinal output shape changed.")
        ordinal_age_distribution(outputs)
        max_equivalence_error = None
        if size == 128:
            np.testing.assert_allclose(outputs, baseline, atol=1e-5, rtol=1e-5)
            max_equivalence_error = float(np.max(np.abs(outputs - baseline)))
        trainable_count = unfreeze_tail(backbone, PROTOCOL["unfreeze_layer_objects"])
        compile_coral_model(model, PROTOCOL["learning_rate"])
        if int(model.optimizer.iterations.numpy()) != 0:
            raise AssertionError("Optimizer iterations must start at zero.")
        if any(layer.trainable for layer in backbone.layers if isinstance(layer, tf.keras.layers.BatchNormalization)):
            raise AssertionError("BatchNorm must remain frozen.")
        contract = [(weight.name, tuple(weight.shape)) for weight in model.trainable_weights]
        trainable_contracts.append(contract)
        frozen_before = [weight.numpy().copy() for weight in model.non_trainable_weights]
        # Exactly one two-image synthetic optimization step per arm.
        metrics = model.train_on_batch(pixels, np.array([25.0, 65.0], dtype=np.float32), return_dict=True)
        if not np.isfinite(list(metrics.values())).all() or int(model.optimizer.iterations.numpy()) != 1:
            raise AssertionError("Synthetic training step failed.")
        for before, after in zip(frozen_before, model.non_trainable_weights):
            np.testing.assert_array_equal(before, after.numpy())
        after = model(pixels, training=False).numpy()
        with tempfile.TemporaryDirectory(prefix="age-resolution-smoke-") as temporary:
            saved = Path(temporary) / "smoke.keras"
            model.save(saved)
            loaded = tf.keras.models.load_model(saved, compile=False)
            np.testing.assert_allclose(loaded(pixels, training=False).numpy(), after, atol=1e-5, rtol=1e-5)
        rows.append({
            "image_size": size, "parameter_count": model.count_params(),
            "initial_weight_sha256": initial, "trainable_backbone_layer_objects": trainable_count,
            "trainable_tensor_count": len(contract), "optimizer_initial_iterations": 0,
            "optimizer_after_smoke_iterations": 1,
            "same_size_reference_max_logit_difference": max_equivalence_error,
            "frozen_weights_unchanged": True, "serialization_round_trip": True,
            "synthetic_step_metrics": {key: float(value) for key, value in metrics.items()},
        })
        del loaded, model, backbone
    if len(set(initial_digests)) != 1 or trainable_contracts[0] != trainable_contracts[1]:
        raise AssertionError("Initial weights or trainable parameter names/shapes differ between arms.")
    if sha256_file(path) != INPUT_HASHES["model"]:
        raise AssertionError("Reference file was modified.")
    return {
        "state": "passed", "scope": "synthetic images, two single-batch optimization checks",
        "arms": rows, "elapsed_seconds": time.monotonic() - start,
        "tensorflow": tf.__version__, "identical_initial_weights": True,
        "identical_trainable_parameters": True, "reference_file_unchanged": True,
        "calibration_images_loaded": False, "locked_test_images_loaded": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/resolution_study_verification/verification.json")
    args = parser.parse_args()
    result = verify()
    write_json(args.output, result)
    print(__import__("json").dumps(result, indent=2))
