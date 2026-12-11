"""Evaluate controlled image perturbations on one fixed AgeDB validation image per identity.

Only the validation-only prediction CSV is read. The combined AgeDB manifest,
90-subject calibration manifest, and locked-test files are not opened.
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

SELECTION_SEED = "age-intelligence-robustness-v1"
CONDITIONS = (
    "original",
    "dark_gamma_1p8",
    "bright_gamma_0p55",
    "low_resolution_64px",
    "low_resolution_32px",
    "gaussian_blur_sigma2",
    "eye_band_occlusion",
    "lower_face_occlusion",
    "roll_plus15deg",
    "roll_minus15deg",
)
LOCALIZED_OCCLUSION = {"eye_band_occlusion", "lower_face_occlusion"}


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
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "artifacts" / "agedb_robustness",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selection_key(subject_id: str, filename: str) -> str:
    return hashlib.sha256(
        f"{SELECTION_SEED}|{subject_id}|{filename}".encode("utf-8")
    ).hexdigest()


def choose_validation_images(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Choose one validation image per identity without age/image/model fields in the key."""
    selected: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "subject_id", "true_age"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Expected validation-only fields: {sorted(required)}")
        for row in reader:
            subject = row["subject_id"].strip()
            filename = row["filename"].strip()
            if not subject or not filename:
                raise ValueError("Validation source has an empty identity or filename.")
            candidate = {"subject_id": subject, "filename": filename}
            candidate["selection_key"] = selection_key(subject, filename)
            if subject not in selected or candidate["selection_key"] < selected[subject]["selection_key"]:
                selected[subject] = candidate

    if len(selected) != 115:
        raise ValueError(f"Expected 115 AgeDB validation identities; found {len(selected)}.")

    # Attach labels only after identity/image selection is fixed.
    labels: dict[str, float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["filename"].strip() in {x["filename"] for x in selected.values()}:
                labels[row["filename"].strip()] = float(row["true_age"])
    records = sorted(selected.values(), key=lambda row: row["subject_id"])
    for row in records:
        age = labels.get(row["filename"])
        if age is None or not np.isfinite(age) or not 0.0 <= age <= 120.0:
            raise ValueError(f"Missing or invalid selected validation age: {row['filename']}")
        row["age"] = age
    return records, sha256_file(path)


def load_rgb_records(image_root: Path, records: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for row in records:
        relative = Path(row["filename"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe image path: {row['filename']}")
        path = image_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as opened:
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
        digest = sha256_file(path)
        if digest in seen:
            raise ValueError(f"Selected validation images contain an exact duplicate: {row['filename']}")
        seen.add(digest)
        row["image_sha256"] = digest
        row["rgb"] = rgb


def perturb_image(image: np.ndarray, condition: str, base_box: Any, cv2: Any) -> np.ndarray:
    if condition == "original":
        return image.copy()
    if condition == "dark_gamma_1p8":
        lut = np.clip((np.arange(256) / 255.0) ** 1.8 * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(image, lut)
    if condition == "bright_gamma_0p55":
        lut = np.clip((np.arange(256) / 255.0) ** 0.55 * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(image, lut)
    if condition in {"low_resolution_64px", "low_resolution_32px"}:
        max_side = 64 if condition.endswith("64px") else 32
        h, w = image.shape[:2]
        scale = max_side / max(h, w)
        small = cv2.resize(
            image,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if condition == "gaussian_blur_sigma2":
        return cv2.GaussianBlur(image, (0, 0), sigmaX=2.0, sigmaY=2.0)
    if condition in LOCALIZED_OCCLUSION:
        if base_box is None:
            raise ValueError("Localized occlusion requires a baseline face box.")
        result = image.copy()
        h, w = image.shape[:2]
        x0 = max(0, int(np.floor(base_box.x)))
        y0 = max(0, int(np.floor(base_box.y)))
        x1 = min(w, int(np.ceil(base_box.x + base_box.width)))
        y1 = min(h, int(np.ceil(base_box.y + base_box.height)))
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2:
            raise ValueError("Baseline face box is too small for localized occlusion.")
        if condition == "eye_band_occlusion":
            left, right = x0 + round(0.08 * bw), x0 + round(0.92 * bw)
            top, bottom = y0 + round(0.31 * bh), y0 + round(0.45 * bh)
        else:
            left, right = x0 + round(0.06 * bw), x0 + round(0.94 * bw)
            top, bottom = y0 + round(0.58 * bh), y0 + round(0.98 * bh)
        overlay = result.copy()
        cv2.rectangle(overlay, (left, top), (right, bottom), (112, 112, 112), thickness=-1)
        return cv2.addWeighted(overlay, 0.90, result, 0.10, 0.0)
    if condition in {"roll_plus15deg", "roll_minus15deg"}:
        h, w = image.shape[:2]
        angle = 15.0 if condition == "roll_plus15deg" else -15.0
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return cv2.warpAffine(
            image, matrix, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(127, 127, 127),
        )
    raise ValueError(f"Unknown robustness condition: {condition}")


def preprocess_crop(crop: np.ndarray, tf: Any, image_size: int = 128) -> np.ndarray:
    tensor = tf.convert_to_tensor(crop, dtype=tf.float32)
    tensor = tf.image.resize(tensor, (image_size, image_size), antialias=True)
    tensor = tf.keras.applications.mobilenet_v2.preprocess_input(tensor)
    return tensor.numpy()


def decode_batch(model: Any, tf: Any, pixels: list[np.ndarray]) -> list[dict[str, Any]]:
    from age_intelligence.evaluation.interval_calibration import (
        ordinal_age_distribution,
        raw_equal_tailed_intervals,
    )
    from age_intelligence.inference.age_predictor import age_group_probabilities

    logits = np.asarray(model(np.stack(pixels), training=False), dtype=np.float64)
    if logits.shape != (len(pixels), 120):
        raise ValueError(f"Unexpected CORAL output shape: {logits.shape}")
    expected, median, lower, upper = raw_equal_tailed_intervals(logits)
    pmf, _ = ordinal_age_distribution(logits)
    return [
        {
            "expected_age": float(expected[i]),
            "median_age": float(median[i]),
            "raw_interval_lower": float(lower[i]),
            "raw_interval_upper": float(upper[i]),
            "raw_interval_width": float(upper[i] - lower[i]),
            "age_group_probabilities": age_group_probabilities(pmf[i]),
        }
        for i in range(len(pixels))
    ]


def run_condition(
    condition: str,
    records: list[dict[str, Any]],
    base_boxes: dict[str, Any],
    detector: Any,
    model: Any,
    tf: Any,
    batch_size: int,
    image_size: int = 128,
) -> list[dict[str, Any]]:
    from age_intelligence.inference.face_detection import crop_face_square

    results: list[dict[str, Any]] = []
    pixels: list[np.ndarray] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if not pixels:
            return
        decoded = decode_batch(model, tf, pixels)
        for metadata, prediction in zip(pending, decoded):
            probabilities = prediction.pop("age_group_probabilities")
            results.append({**metadata, **prediction,
                "age_group_probabilities": probabilities,
                "age_group": max(probabilities, key=probabilities.get),
            })
        pixels.clear()
        pending.clear()

    for row in records:
        base_box = base_boxes.get(row["filename"])
        if condition in LOCALIZED_OCCLUSION and base_box is None:
            results.append({
                "condition": condition,
                "subject_id": row["subject_id"],
                "filename": row["filename"],
                "age": row["age"],
                "status": "not_eligible_baseline_face_not_found",
                "detector_score": None,
            })
            continue
        transformed = perturb_image(row["rgb"], condition, base_box, detector._cv2)
        detections = detector.detect(transformed)
        if not detections:
            results.append({
                "condition": condition,
                "subject_id": row["subject_id"],
                "filename": row["filename"],
                "age": row["age"],
                "status": "no_face_detected",
                "detector_score": None,
            })
            continue
        selected = detections[0]
        crop = crop_face_square(transformed, selected, margin_ratio=0.0)
        pixels.append(preprocess_crop(crop, tf, image_size))
        pending.append({
            "condition": condition,
            "subject_id": row["subject_id"],
            "filename": row["filename"],
            "age": row["age"],
            "status": "prediction_ready",
            "detector_score": float(selected.score),
        })
        if len(pixels) >= batch_size:
            flush()
    flush()
    if len(results) != len(records):
        raise RuntimeError(f"Condition {condition} returned {len(results)} rows, expected {len(records)}.")
    return results


def bootstrap_mean_ci(values: list[float], replicates: int, seed: int) -> list[float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(arr), size=(replicates, len(arr)))
    boot_means = arr[samples].mean(axis=1)
    return [float(x) for x in np.quantile(boot_means, [0.025, 0.975])]


def condition_summary(
    condition: str,
    rows: list[dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    replicate_count: int,
    seed: int,
) -> dict[str, Any]:
    from age_intelligence.evaluation.age_metrics import age_band, classification_metrics, regression_report

    eligible = [r for r in rows if r["status"] != "not_eligible_baseline_face_not_found"]
    successful = [r for r in rows if r["status"] == "prediction_ready"]
    common = [r for r in successful if r["filename"] in baseline]
    median_report = regression_report(
        [r["age"] for r in successful], [r["median_age"] for r in successful],
        [r["subject_id"] for r in successful],
    ) if successful else None
    expected_report = regression_report(
        [r["age"] for r in successful], [r["expected_age"] for r in successful],
        [r["subject_id"] for r in successful],
    ) if successful else None

    age_deltas = [float(r["median_age"]) - baseline[r["filename"]]["median_age"] for r in common]
    abs_age_deltas = [abs(delta) for delta in age_deltas]
    paired_error_deltas = [
        abs(float(r["median_age"]) - float(r["age"]))
        - abs(baseline[r["filename"]]["median_age"] - float(r["age"]))
        for r in common
    ]
    paired_width_deltas = [
        float(r["raw_interval_width"]) - baseline[r["filename"]]["raw_interval_width"]
        for r in common
    ]
    detection_by_age_band = []
    for low, high, label in ((0, 12, "0-12"), (13, 19, "13-19"), (20, 39, "20-39"), (40, 59, "40-59"), (60, 120, "60+")):
        band = [r for r in eligible if low <= float(r["age"]) <= high]
        found = sum(r["status"] == "prediction_ready" for r in band)
        detection_by_age_band.append({
            "age_group": label,
            "eligible_count": len(band),
            "detected_count": found,
            "detection_rate": found / len(band) if band else None,
        })
    group_metrics = None
    if successful:
        group_metrics = classification_metrics(
            [age_band(float(r["age"])) for r in successful],
            [r["age_group"] for r in successful],
        )
    return {
        "condition": condition,
        "eligible_images": len(eligible),
        "not_eligible_count": len(rows) - len(eligible),
        "face_detected_count": len(successful),
        "no_face_count": len(eligible) - len(successful),
        "detection_rate_among_eligible": len(successful) / len(eligible) if eligible else None,
        "overall_completion_rate_of_115": len(successful) / len(rows),
        "detection_by_true_age_group": detection_by_age_band,
        "median_decode_metrics_conditional_on_detection": median_report,
        "expected_decode_metrics_conditional_on_detection": expected_report,
        "age_group_from_pmf": group_metrics,
        "paired_prediction_change": {
            "matched_identity_count": len(common),
            "mean_signed_age_shift_years": float(np.mean(age_deltas)) if age_deltas else None,
            "mean_absolute_age_shift_years": float(np.mean(abs_age_deltas)) if abs_age_deltas else None,
            "median_absolute_age_shift_years": float(np.median(abs_age_deltas)) if abs_age_deltas else None,
            "p90_absolute_age_shift_years": float(np.quantile(abs_age_deltas, 0.90)) if abs_age_deltas else None,
            "mean_absolute_age_shift_identity_bootstrap_95pct_ci_years": bootstrap_mean_ci(
                abs_age_deltas, replicate_count, seed + 1000
            ),
            "mean_raw_interval_width_change_vs_original_years": (
                float(np.mean(paired_width_deltas)) if paired_width_deltas else None
            ),
            "raw_interval_width_change_identity_bootstrap_95pct_ci_years": bootstrap_mean_ci(
                paired_width_deltas, replicate_count, seed + 2000
            ),
            "mean_raw_interval_width_years": (
                float(np.mean([r["raw_interval_width"] for r in successful])) if successful else None
            ),
        },
        "paired_median_mae_change_vs_original": {
            "identity_count": len(paired_error_deltas),
            "mean_change_years": float(np.mean(paired_error_deltas)) if paired_error_deltas else None,
            "identity_bootstrap_95pct_ci_years": bootstrap_mean_ci(
                paired_error_deltas, replicate_count, seed
            ),
        },
        "interpretation_note": "Synthetic image changes are controlled stress tests, not naturally occurring conditions.",
    }


def original_quality(records: list[dict[str, Any]], base_boxes: dict[str, Any], cv2: Any) -> dict[str, Any]:
    from age_intelligence.inference.face_detection import FaceDetection

    measurements: list[dict[str, float | str]] = []
    for row in records:
        box = base_boxes.get(row["filename"])
        if box is None:
            continue
        gray = cv2.cvtColor(row["rgb"], cv2.COLOR_RGB2GRAY)
        landmarks = box.landmarks
        eye_mid = (landmarks[0][0] + landmarks[1][0]) / 2.0 if len(landmarks) >= 3 else 0.0
        eye_distance = abs(landmarks[1][0] - landmarks[0][0]) if len(landmarks) >= 3 else 1.0
        nose_offset = abs(landmarks[2][0] - eye_mid) / max(eye_distance, 1.0) if len(landmarks) >= 3 else float("nan")
        measurements.append({
            "subject_id": row["subject_id"],
            "filename": row["filename"],
            "age": row["age"],
            "face_area_fraction": box.area / float(row["rgb"].shape[0] * row["rgb"].shape[1]),
            "face_height_px": box.height,
            "luminance_mean": float(np.mean(gray)),
            "contrast_std": float(np.std(gray)),
            "sharpness_laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "nose_eye_asymmetry_proxy": float(nose_offset),
        })

    quality_groups: dict[str, list[dict[str, Any]]] = {}
    metrics: dict[str, Any] = {}
    for field, label, select_low in (
        ("face_area_fraction", "smallest_face_area_quartile", True),
        ("luminance_mean", "darkest_luminance_quartile", True),
        ("luminance_mean", "brightest_luminance_quartile", False),
        ("sharpness_laplacian_var", "lowest_sharpness_quartile", True),
        ("nose_eye_asymmetry_proxy", "highest_pose_asymmetry_proxy_quartile", False),
    ):
        values = np.asarray([float(x[field]) for x in measurements], dtype=np.float64)
        threshold = float(np.quantile(values, 0.25 if select_low else 0.75))
        selected = [
            item for item in measurements
            if (float(item[field]) <= threshold if select_low else float(item[field]) >= threshold)
        ]
        quality_groups[label] = selected
        metrics[label] = {
            "count": len(selected),
            "threshold": threshold,
            "measurement": field,
            "note": "Exploratory validation-only observational subgroup; not a ground-truth condition label.",
        }
    metrics["pose_proxy_warning"] = (
        "Nose-to-eye horizontal asymmetry is only a rough yaw/asymmetry proxy; it is not ground-truth pose."
    )
    return {"measurements": measurements, "groups": quality_groups, "group_definitions": metrics}


def main() -> None:
    args = parse_args()
    if args.threads < 1 or args.batch_size < 1 or args.bootstrap_replicates < 1000:
        raise ValueError("Threads and batch size must be positive; use >=1,000 bootstrap replicates.")
    for path in (args.image_root, args.validation_predictions, args.model_path, args.detector_model_path):
        if not path.exists():
            raise FileNotFoundError(path)

    records, source_hash = choose_validation_images(args.validation_predictions)
    load_rgb_records(args.image_root, records)
    import tensorflow as tf

    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square
    from age_intelligence.models import coral_age as _coral_age  # noqa: F401

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))
    model = tf.keras.models.load_model(args.model_path, compile=False)
    detector = YuNetFaceDetector(args.detector_model_path, score_threshold=0.60)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_boxes: dict[str, Any] = {}
    baseline_rows: list[dict[str, Any]] = []
    base_pixels: list[np.ndarray] = []
    base_metadata: list[dict[str, Any]] = []

    def flush_baseline() -> None:
        if not base_pixels:
            return
        decoded = decode_batch(model, tf, base_pixels)
        for metadata, prediction in zip(base_metadata, decoded):
            probabilities = prediction.pop("age_group_probabilities")
            baseline_rows.append({**metadata, **prediction,
                "age_group_probabilities": probabilities,
                "age_group": max(probabilities, key=probabilities.get),
            })
        base_pixels.clear()
        base_metadata.clear()

    for row in records:
        detections = detector.detect(row["rgb"])
        selected = detections[0] if detections else None
        base_boxes[row["filename"]] = selected
        if selected is None:
            baseline_rows.append({
                "condition": "original", "subject_id": row["subject_id"],
                "filename": row["filename"], "age": row["age"],
                "status": "no_face_detected", "detector_score": None,
            })
            continue
        crop = crop_face_square(row["rgb"], selected, margin_ratio=0.0)
        base_pixels.append(preprocess_crop(crop, tf))
        base_metadata.append({
            "condition": "original", "subject_id": row["subject_id"],
            "filename": row["filename"], "age": row["age"],
            "status": "prediction_ready", "detector_score": float(selected.score),
        })
        if len(base_pixels) >= args.batch_size:
            flush_baseline()
    flush_baseline()
    if len(baseline_rows) != len(records):
        raise RuntimeError("Original-image predictions are incomplete.")

    original_index = {row["filename"]: row for row in baseline_rows if row["status"] == "prediction_ready"}
    condition_rows: dict[str, list[dict[str, Any]]] = {"original": baseline_rows}
    summaries: list[dict[str, Any]] = []
    for index, condition in enumerate(CONDITIONS[1:]):
        print(f"Running condition {index + 1}/{len(CONDITIONS) - 1}: {condition}", flush=True)
        rows = run_condition(
            condition, records, base_boxes, detector, model, tf, args.batch_size
        )
        condition_rows[condition] = rows
        summaries.append(condition_summary(
            condition, rows, original_index, args.bootstrap_replicates,
            args.bootstrap_seed + index,
        ))
        with (args.output_dir / f"predictions_{condition}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            fields = [
                "condition", "subject_id", "filename", "age", "status",
                "detector_score", "expected_age", "median_age", "raw_interval_lower",
                "raw_interval_upper", "raw_interval_width", "age_group",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row.get(key) for key in fields} for row in rows)

    # Save the baseline predictions and a split-independent, label-free selection manifest.
    with (args.output_dir / "predictions_original.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "condition", "subject_id", "filename", "age", "status", "detector_score",
            "expected_age", "median_age", "raw_interval_lower", "raw_interval_upper",
            "raw_interval_width", "age_group",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in baseline_rows)
    with (args.output_dir / "selection_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["subject_id", "filename", "selection_key", "image_sha256"])
        writer.writeheader()
        writer.writerows({k: row[k] for k in ("subject_id", "filename", "selection_key", "image_sha256")} for row in records)

    quality = original_quality(records, base_boxes, detector._cv2)
    for group_name, selected_rows in quality["groups"].items():
        base_selected = [original_index[row["filename"]] for row in selected_rows if row["filename"] in original_index]
        from age_intelligence.evaluation.age_metrics import regression_report
        quality["group_definitions"][group_name]["median_decode_metrics"] = regression_report(
            [float(row["age"]) for row in base_selected],
            [float(row["median_age"]) for row in base_selected],
            [row["subject_id"] for row in base_selected],
        ) if base_selected else None

    report = {
        "status": "AgeDB_validation_only; no_combined_manifest_calibration_or_locked_test_file_opened",
        "selection": {
            "method": "one image per validation identity, minimum SHA-256 rank of seed|subject_id|filename",
            "seed": SELECTION_SEED,
            "selection_uses_age_quality_or_model_output": False,
            "identity_count": len(records),
            "source_validation_predictions_sha256": source_hash,
            "selected_image_hashes_computed_and_unique": True,
        },
        "model_sha256": sha256_file(args.model_path),
        "detector_model_sha256": sha256_file(args.detector_model_path),
        "detector_score_threshold": 0.60,
        "crop_margin_ratio": 0.0,
        "batch_size": args.batch_size,
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "conditions": [
            {"name": "dark_gamma_1p8", "definition": "pixel intensity gamma=1.8"},
            {"name": "bright_gamma_0p55", "definition": "pixel intensity gamma=0.55"},
            {"name": "low_resolution_64px", "definition": "downsample longest image side to 64 pixels, then upsample"},
            {"name": "low_resolution_32px", "definition": "downsample longest image side to 32 pixels, then upsample"},
            {"name": "gaussian_blur_sigma2", "definition": "Gaussian blur sigma=2 pixels"},
            {"name": "eye_band_occlusion", "definition": "synthetic opaque gray band over the eye region; anchored to original YuNet box"},
            {"name": "lower_face_occlusion", "definition": "synthetic opaque gray patch over lower face; anchored to original YuNet box"},
            {"name": "roll_plus15deg", "definition": "in-plane image roll +15 degrees; not 3D yaw"},
            {"name": "roll_minus15deg", "definition": "in-plane image roll -15 degrees; not 3D yaw"},
        ],
        "original_quality_subgroups": quality["group_definitions"],
        "original_condition": condition_summary(
            "original", baseline_rows, original_index, args.bootstrap_replicates,
            args.bootstrap_seed - 1,
        ),
        "results": summaries,
        "limitations": [
            "One image per validation identity gives 115 independent identity-level units; subgroup estimates are exploratory and imprecise.",
            "AgeDB images are face chips, not full-scene photographs. Use APPA-REAL official validation images separately for backgrounds and face-size variation.",
            "Synthetic exposure, resolution, blur, and occlusion are not natural capture conditions. Eye bands are not real glasses; lower-face patches are not real masks.",
            "In-plane roll does not simulate 3D head yaw/pitch. The landmark asymmetry measure is only a proxy, not pose ground truth.",
            "AgeDB validation has already influenced checkpoint/method selection; these are development results, not an independent final estimate.",
            "Intervals from CORAL are raw and uncalibrated under these changes; their widths are descriptive only.",
        ],
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "opencv": detector._cv2.__version__,
        "device": "CPU",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output_dir / "robustness_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Local robustness outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
