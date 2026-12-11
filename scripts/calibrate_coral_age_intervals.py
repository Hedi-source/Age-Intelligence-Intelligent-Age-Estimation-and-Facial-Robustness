"""Calibrate CORAL age intervals using only fixed calibration identities.

This script accepts a calibration manifest only; it has no locked-test input.
It runs inference, fits a signed split-conformal correction, and writes local
calibration artifacts. The calibration-set coverage printed here is an
in-sample fit diagnostic, not an independent estimate of final coverage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument(
        "--calibration-manifest", type=Path,
        default=PROJECT_ROOT / "work" / "agedb_calibration" / "calibration_manifest.csv",
    )
    parser.add_argument(
        "--model-path", type=Path,
        default=PROJECT_ROOT / "artifacts" / "seed_comparison" / "coral_seed_43" / "best_model.keras",
    )
    parser.add_argument(
        "--split-metadata", type=Path,
        default=PROJECT_ROOT / "work" / "agedb_calibration" / "split_metadata.json",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "artifacts" / "age_interval_calibration" / "coral_seed_43",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--lower-quantile", type=float, default=0.05)
    parser.add_argument("--upper-quantile", type=float, default=0.95)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"subject_id", "filename", "sha256", "age"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Calibration manifest must contain: {sorted(required)}")
    if len({row["subject_id"] for row in rows}) != len(rows):
        raise ValueError("Calibration must contain exactly one selected image per subject.")
    if any(not row[column].strip() for row in rows for column in required):
        raise ValueError("Calibration manifest has a blank required value.")
    return rows


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and thread count must be positive.")
    if not args.calibration_manifest.is_file():
        raise FileNotFoundError(args.calibration_manifest)
    if not args.model_path.is_file():
        raise FileNotFoundError(args.model_path)
    if not args.split_metadata.is_file():
        raise FileNotFoundError(args.split_metadata)
    if args.image_size != 128:
        raise ValueError("This calibrated checkpoint was trained with 128x128 inputs.")

    import numpy as np
    import tensorflow as tf

    # Import registers the project's custom CORAL layer for Keras deserialization.
    from age_intelligence.models import coral_age as _coral_age  # noqa: F401
    from age_intelligence.evaluation.interval_calibration import (
        apply_conformal_correction,
        apply_interval_calibration,
        fit_split_conformal_correction,
        interval_metrics,
        raw_equal_tailed_intervals,
    )

    rows = load_manifest(args.calibration_manifest)
    ages = np.asarray([float(row["age"]) for row in rows], dtype=np.float64)
    if np.any((ages < 0.0) | (ages > 120.0)):
        raise ValueError("Calibration age labels fall outside the model's [0, 120] support.")

    image_paths: list[str] = []
    for row in rows:
        path = args.image_root / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Image hash does not match the fixed manifest: {path.name}")
        image_paths.append(str(path.resolve()))

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))

    def preprocess(path: tf.Tensor) -> tf.Tensor:
        data = tf.io.read_file(path)
        image = tf.io.decode_jpeg(data, channels=3)
        image = tf.image.resize(image, (args.image_size, args.image_size), antialias=True)
        return tf.keras.applications.mobilenet_v2.preprocess_input(image)

    dataset = tf.data.Dataset.from_tensor_slices(image_paths)
    dataset = dataset.map(preprocess, num_parallel_calls=2, deterministic=True)
    dataset = dataset.batch(args.batch_size, drop_remainder=False).prefetch(1)

    model = tf.keras.models.load_model(args.model_path, compile=False)
    logits = np.asarray(model.predict(dataset, verbose=0), dtype=np.float64)
    if logits.ndim != 2 or logits.shape[0] != len(rows) or logits.shape[1] != 120:
        raise ValueError(f"Unexpected CORAL output shape: {logits.shape}; expected (n, 120).")

    expected, median, raw_lower, raw_upper = raw_equal_tailed_intervals(
        logits, args.lower_quantile, args.upper_quantile
    )
    calibration = fit_split_conformal_correction(
        true_ages=ages,
        raw_lower=raw_lower,
        raw_upper=raw_upper,
        alpha=args.alpha,
        lower_quantile=args.lower_quantile,
        upper_quantile=args.upper_quantile,
        min_age=0.0,
        max_age=float(logits.shape[1]),
    )
    pre_domain_lower, pre_domain_upper, pre_domain_fallback_count = apply_conformal_correction(
        raw_lower, raw_upper, calibration.correction_years
    )
    calibrated_lower, calibrated_upper, fallback_count, empty_count = apply_interval_calibration(
        raw_lower, raw_upper, calibration
    )
    if fallback_count != pre_domain_fallback_count:
        raise RuntimeError("Conformal fallback count changed during support intersection.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_dir / "calibration_predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = [
            "subject_id", "filename", "true_age", "expected_age", "median_age",
            "raw_lower", "raw_upper", "conformal_score",
            "pre_domain_lower", "pre_domain_upper",
            "calibrated_lower", "calibrated_upper", "calibrated_width",
            "negative_correction_fallback", "support_intersection_empty",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        scores = np.maximum(raw_lower - ages, ages - raw_upper)
        for i, row in enumerate(rows):
            writer.writerow({
                "subject_id": row["subject_id"],
                "filename": row["filename"],
                "true_age": float(ages[i]),
                "expected_age": float(expected[i]),
                "median_age": float(median[i]),
                "raw_lower": float(raw_lower[i]),
                "raw_upper": float(raw_upper[i]),
                "conformal_score": float(scores[i]),
                "pre_domain_lower": float(pre_domain_lower[i]),
                "pre_domain_upper": float(pre_domain_upper[i]),
                "calibrated_lower": float(calibrated_lower[i]),
                "calibrated_upper": float(calibrated_upper[i]),
                "calibrated_width": float(max(0.0, calibrated_upper[i] - calibrated_lower[i])),
                "negative_correction_fallback": bool(
                    calibration.correction_years < 0.0
                    and raw_lower[i] - calibration.correction_years
                    > raw_upper[i] + calibration.correction_years
                ),
                "support_intersection_empty": bool(
                    calibrated_lower[i] > calibrated_upper[i]
                ),
            })

    # These same 90 labels were used to fit the correction, so their coverage
    # is a fit diagnostic rather than an independent estimate. Do not attach a
    # Wilson confidence interval to these in-sample numbers.
    raw_metrics = interval_metrics(ages, raw_lower, raw_upper, include_wilson_ci=False)
    pre_domain_metrics = interval_metrics(
        ages, pre_domain_lower, pre_domain_upper, include_wilson_ci=False
    )
    corrected_metrics = interval_metrics(
        ages, calibrated_lower, calibrated_upper, include_wilson_ci=False
    )
    split_metadata = json.loads(args.split_metadata.read_text(encoding="utf-8"))
    results = {
        "status": "calibration_fitted; final test not accessed",
        "calibration_set_metrics_are_in_sample_diagnostics": True,
        "model_path": str(args.model_path),
        "model_sha256": sha256_file(args.model_path),
        "calibration_manifest_sha256": sha256_file(args.calibration_manifest),
        "split_metadata_sha256": sha256_file(args.split_metadata),
        "split_seed": split_metadata["selection_seed"],
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "device_names": [device.name for device in tf.config.list_physical_devices()],
        "calibration_subjects": len(rows),
        "calibration_alpha": args.alpha,
        "raw_interval": {
            "method": "discrete equal-tailed CORAL PMF quantiles",
            "lower_quantile": args.lower_quantile,
            "upper_quantile": args.upper_quantile,
            "metrics": raw_metrics,
        },
        "support_intersection": {
            "domain_min_age": calibration.min_age,
            "domain_max_age": calibration.max_age,
            "operation": "intersect corrected interval with [min_age, max_age]",
            "correction_refit_or_adjusted": False,
            "pre_domain_corrected_metrics": pre_domain_metrics,
        },
        "conformal_calibration": {
            "method": "signed split-conformal correction of CORAL quantile intervals",
            "order_statistic_rank_1_based": calibration.order_statistic_rank,
            "correction_years": calibration.correction_years,
            "negative_correction_fallback_count": fallback_count,
            "support_intersection_empty_count": empty_count,
            "metrics_in_sample_diagnostic_only": corrected_metrics,
        },
        "locked_test_labels_loaded": False,
        "locked_test_predictions_made": False,
    }
    (args.output_dir / "calibration_metadata.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.output_dir / "calibrator.json").write_text(
        json.dumps(calibration.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, allow_nan=False))
    print(f"Local calibration artifacts written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
