"""Compare YuNet crop margins using a validation-only prediction manifest.

This script intentionally does not open the combined AgeDB manifest, any
calibration manifest, or any locked-test file. Its input file contains only
the previously materialized AgeDB validation records.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
PRIMARY_AGE_DECODER = "expected_age"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument(
        "--validation-predictions", type=Path,
        default=PROJECT_ROOT / "artifacts" / "seed_comparison" / "coral_seed_43" / "agedb_validation_predictions.csv",
    )
    parser.add_argument(
        "--model-path", type=Path,
        default=PROJECT_ROOT / "artifacts" / "seed_comparison" / "coral_seed_43" / "best_model.keras",
    )
    parser.add_argument(
        "--detector-model-path", type=Path,
        default=PROJECT_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "crop_margin_validation")
    parser.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.15, 0.30])
    parser.add_argument("--score-threshold", type=float, default=0.60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--expected-validation-images", type=int, default=3406)
    parser.add_argument("--expected-validation-subjects", type=int, default=115)
    return parser.parse_args()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_validation_records(predictions_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load only the validation-only CSV produced by the earlier run."""
    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)
    required = {"filename", "subject_id", "true_age"}
    records: list[dict[str, Any]] = []
    with predictions_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Validation-only predictions file must contain columns: "
                f"{sorted(required)}"
            )
        for row in reader:
            filename = row["filename"].strip()
            subject_id = row["subject_id"].strip()
            try:
                age = float(row["true_age"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid validation age for {filename}") from exc
            if not filename or not subject_id:
                raise ValueError("Validation predictions file has an empty filename or subject ID.")
            if not np.isfinite(age) or not 0.0 <= age <= 120.0:
                raise ValueError(f"Validation age outside model support for {filename}.")
            records.append({"filename": filename, "subject_id": subject_id, "age": age})

    filenames = [row["filename"] for row in records]
    if not records or any(not value for value in filenames):
        raise ValueError("No valid validation records found in the AgeDB manifest.")
    if len(filenames) != len(set(filenames)):
        raise ValueError("Validation filenames must be unique.")
    source_hash = sha256_file(predictions_path)
    return records, source_hash


def validate_images(image_root: Path, records: list[dict[str, Any]]) -> None:
    """Hash each validation image and add its digest to the local record."""
    seen_hashes: set[str] = set()
    for row in records:
        relative = Path(row["filename"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe validation filename: {row['filename']}")
        path = image_root / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Validation image is missing: {path}")
        actual = sha256_file(path)
        if actual in seen_hashes:
            raise ValueError(f"Exact duplicate in validation selection: {row['filename']}")
        seen_hashes.add(actual)
        row["image_sha256"] = actual


def flush_batch(
    model: Any,
    tf: Any,
    batch_pixels: list[np.ndarray],
    batch_metadata: list[dict[str, Any]],
    margin: float,
    results: list[dict[str, Any]],
) -> None:
    if not batch_pixels:
        return
    from age_intelligence.evaluation.interval_calibration import (
        ordinal_age_distribution,
        raw_equal_tailed_intervals,
    )
    from age_intelligence.inference.age_predictor import age_group_probabilities

    logits = np.asarray(model(np.stack(batch_pixels), training=False), dtype=np.float64)
    expected, median, _, _ = raw_equal_tailed_intervals(logits)
    pmf, _ = ordinal_age_distribution(logits)
    for index, metadata in enumerate(batch_metadata):
        band_probs = age_group_probabilities(pmf[index])
        results.append({
            **metadata,
            "crop_margin_ratio": margin,
            "expected_age": float(expected[index]),
            "median_age": float(median[index]),
            "age_group": max(band_probs, key=band_probs.get),
            "age_group_probabilities": band_probs,
        })
    batch_pixels.clear()
    batch_metadata.clear()


def age_group_metrics(rows: list[dict[str, Any]], age_band: Any) -> dict[str, float | int]:
    from age_intelligence.evaluation.age_metrics import classification_metrics

    return classification_metrics(
        [age_band(row["age"]) for row in rows],
        [row["age_group"] for row in rows],
    )


def summarize_margin(
    records: list[dict[str, Any]], all_results: list[dict[str, Any]], margin: float
) -> dict[str, Any]:
    from age_intelligence.evaluation.age_metrics import age_band, regression_report

    margin_results = [row for row in all_results if row["crop_margin_ratio"] == margin]
    successes = [row for row in margin_results if row["status"] == "prediction_ready"]
    subjects = [row["subject_id"] for row in successes]
    ages = [row["age"] for row in successes]
    median_ages = [row["median_age"] for row in successes]
    expected_ages = [row["expected_age"] for row in successes]
    return {
        "crop_margin_ratio": margin,
        "primary_point_estimate": PRIMARY_AGE_DECODER,
        "image_count": len(records),
        "detected_count": len(successes),
        "no_face_count": len(records) - len(successes),
        "face_detection_rate": len(successes) / len(records),
        "detector_score_mean": (
            float(np.mean([row["detector_score"] for row in successes])) if successes else None
        ),
        "median_decode": regression_report(ages, median_ages, subjects) if successes else None,
        "expected_age_decode": regression_report(ages, expected_ages, subjects) if successes else None,
        "age_group_from_pmf": age_group_metrics(successes, age_band) if successes else None,
        "mae_scope": "conditional on successful face detection; detection rate reported separately",
    }


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and thread count must be positive.")
    if not 0.0 < args.score_threshold < 1.0:
        raise ValueError("Score threshold must be between 0 and 1.")
    if not args.margins or len(set(args.margins)) != len(args.margins):
        raise ValueError("Provide unique crop margins.")
    if any(not np.isfinite(margin) or not 0.0 <= margin <= 1.0 for margin in args.margins):
        raise ValueError("Crop margins must be finite values in [0, 1].")
    for required_path in (args.image_root, args.model_path, args.detector_model_path):
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    records, validation_predictions_hash = load_validation_records(args.validation_predictions)
    subjects = {row["subject_id"] for row in records}
    if len(records) != args.expected_validation_images:
        raise ValueError(
            f"Expected {args.expected_validation_images} validation images; got {len(records)}."
        )
    if len(subjects) != args.expected_validation_subjects:
        raise ValueError(
            f"Expected {args.expected_validation_subjects} validation subjects; got {len(subjects)}."
        )
    validate_images(args.image_root, records)

    import tensorflow as tf

    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square
    from age_intelligence.models import coral_age as _coral_age  # noqa: F401

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))
    model = tf.keras.models.load_model(args.model_path, compile=False)
    detector = YuNetFaceDetector(
        args.detector_model_path, score_threshold=args.score_threshold
    )
    model_hash = sha256_file(args.model_path)
    detector_hash = sha256_file(args.detector_model_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict[str, Any]] = []
    # Detect and infer one complete margin at a time, keeping memory bounded.
    for margin in args.margins:
        pixels: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        completed: list[dict[str, Any]] = []
        for row in records:
            image_path = args.image_root / row["filename"]
            with Image.open(image_path) as opened:
                rgb = np.asarray(
                    ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8
                )
            detections = detector.detect(rgb)
            if not detections:
                completed.append({
                    "filename": row["filename"],
                    "subject_id": row["subject_id"],
                    "age": row["age"],
                    "image_sha256": row["image_sha256"],
                    "status": "no_face_detected",
                    "detector_score": None,
                    "crop_margin_ratio": margin,
                    "expected_age": None,
                    "median_age": None,
                    "age_group": None,
                    "age_group_probabilities": None,
                })
                continue

            selected = detections[0]
            crop = crop_face_square(rgb, selected, margin)
            tensor = tf.convert_to_tensor(crop, dtype=tf.float32)
            tensor = tf.image.resize(tensor, (128, 128), antialias=True)
            tensor = tf.keras.applications.mobilenet_v2.preprocess_input(tensor)
            pixels.append(tensor.numpy())
            metadata.append({
                "filename": row["filename"],
                "subject_id": row["subject_id"],
                "age": row["age"],
                "image_sha256": row["image_sha256"],
                "status": "prediction_ready",
                "detector_score": float(selected.score),
            })
            if len(pixels) >= args.batch_size:
                flush_batch(model, tf, pixels, metadata, margin, completed)

        flush_batch(model, tf, pixels, metadata, margin, completed)
        if len(completed) != len(records):
            raise RuntimeError("Some validation images were lost during batched inference.")
        all_results.extend(completed)

    summaries = [summarize_margin(records, all_results, margin) for margin in args.margins]
    report = {
        "status": "development_validation_only; this_evaluator_does_not_open_locked_test_data",
        "dataset": "AgeDB validation split",
        "image_count": len(records),
        "subject_count": len(subjects),
        "validation_predictions_sha256": validation_predictions_hash,
        "validation_image_hashes_computed_and_unique": True,
        "model_sha256": model_hash,
        "detector_model_sha256": detector_hash,
        "detector_score_threshold": args.score_threshold,
        "crop_margins_compared": args.margins,
        "primary_age_decoder": "CORAL expected age (PMF mean); median age is secondary",
        "primary_model_selection_metric": "expected_age_decode.subject_macro_mae",
        "input_size": [128, 128],
        "batch_size": args.batch_size,
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "opencv": detector._cv2.__version__,
        "device_names": [device.name for device in tf.config.list_physical_devices("GPU")]
        or ["CPU"],
        "metrics": summaries,
        "limitations": [
            "AgeDB validation has already been used for checkpoint/method selection; these are development metrics, not an unbiased final estimate.",
            "MAE is conditional on face detection; the detection rate is reported separately.",
            "The script consumes only the validation-only predictions CSV and never opens the combined AgeDB manifest or locked-test files; this statement describes this evaluator, not the historical training loader.",
            "This comparison selects crop margin only; it does not establish robustness to all challenge conditions.",
        ],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    # Store private per-image records only in Git-ignored artifacts.
    for margin in args.margins:
        tag = f"{margin:.3f}".replace(".", "p")
        out_path = args.output_dir / f"predictions_margin_{tag}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as stream:
            columns = [
                "filename", "subject_id", "age", "image_sha256", "status", "detector_score",
                "crop_margin_ratio", "expected_age", "median_age", "age_group",
            ]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(
                {key: row.get(key) for key in columns}
                for row in all_results if row["crop_margin_ratio"] == margin
            )
    report_path = args.output_dir / "crop_margin_summary.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Local predictions and report: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
