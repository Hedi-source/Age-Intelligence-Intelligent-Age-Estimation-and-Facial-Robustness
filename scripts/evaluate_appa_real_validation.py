"""Evaluate full-image and supplied-crop age inference on APPA-REAL validation only.

Reads only gt_avg_valid.csv and files inside the official valid/ directory.
It never opens the official test CSVs, combined local manifest, or work audit.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--validation-labels", type=Path,
        default=PROJECT_ROOT / "work" / "appa_real" / "validation_only_manifest.csv",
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
        default=PROJECT_ROOT / "artifacts" / "appa_real_validation_full_image",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_validation_manifest(dataset_root: Path, output_path: Path) -> str:
    """Create an ignored validation-only CSV using official valid labels only."""
    labels_path = dataset_root / "gt_avg_valid.csv"
    valid_dir = dataset_root / "valid"
    if not labels_path.is_file() or not valid_dir.is_dir():
        raise FileNotFoundError("Expected official APPA-REAL valid folder and gt_avg_valid.csv.")
    rows: list[dict[str, str]] = []
    names: set[str] = set()
    with labels_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"file_name", "real_age", "apparent_age_avg", "apparent_age_std", "num_ratings"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Official validation labels must contain: {sorted(required)}")
        for row in reader:
            name = row["file_name"].strip()
            if not name or name in names or Path(name).name != name:
                raise ValueError(f"Empty, duplicated, or unsafe APPA validation filename: {name}")
            names.add(name)
            real_age = float(row["real_age"])
            if not 0.0 <= real_age <= 120.0:
                raise ValueError(f"APPA validation real age outside [0,120]: {name}")
            original = valid_dir / name
            face_crop = valid_dir / f"{name}_face.jpg"
            if not original.is_file() or not face_crop.is_file():
                raise FileNotFoundError(f"APPA validation original/crop missing for {name}")
            rows.append({
                "file_name": name,
                "real_age": str(real_age),
                "apparent_age_avg": row["apparent_age_avg"].strip(),
                "apparent_age_std": row["apparent_age_std"].strip(),
                "num_ratings": row["num_ratings"].strip(),
                "original_sha256": sha256(original),
                "face_crop_sha256": sha256(face_crop),
            })
    if len(rows) != 1500:
        raise ValueError(f"Expected 1,500 official validation images; got {len(rows)}")
    hashes = [row["original_sha256"] for row in rows]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Exact duplicate original images found within APPA-REAL validation.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["file_name", "real_age", "apparent_age_avg", "apparent_age_std", "num_ratings", "original_sha256", "face_crop_sha256"]
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return sha256(output_path)


def preprocess(rgb: np.ndarray, tf: Any) -> np.ndarray:
    tensor = tf.convert_to_tensor(rgb, dtype=tf.float32)
    tensor = tf.image.resize(tensor, (128, 128), antialias=True)
    tensor = tf.keras.applications.mobilenet_v2.preprocess_input(tensor)
    return tensor.numpy()


def predict_batch(model: Any, pixels: list[np.ndarray]) -> list[dict[str, Any]]:
    from age_intelligence.evaluation.interval_calibration import (
        ordinal_age_distribution,
        raw_equal_tailed_intervals,
    )
    from age_intelligence.inference.age_predictor import age_group_probabilities

    logits = np.asarray(model(np.stack(pixels), training=False), dtype=np.float64)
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


def infer_originals(
    rows: list[dict[str, str]], root: Path, detector: Any, model: Any, tf: Any, batch_size: int
) -> list[dict[str, Any]]:
    from age_intelligence.inference.face_detection import crop_face_square

    results: list[dict[str, Any]] = []
    pixels: list[np.ndarray] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if not pixels:
            return
        for meta, prediction in zip(pending, predict_batch(model, pixels)):
            probabilities = prediction.pop("age_group_probabilities")
            results.append({**meta, **prediction,
                "age_group_probabilities": probabilities,
                "age_group": max(probabilities, key=probabilities.get),
            })
        pixels.clear()
        pending.clear()

    for row in rows:
        path = root / "valid" / row["file_name"]
        with Image.open(path) as opened:
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        gray = detector._cv2.cvtColor(rgb, detector._cv2.COLOR_RGB2GRAY)
        base = {
            "filename": row["file_name"], "age": float(row["real_age"]),
            "width_px": w, "height_px": h,
            "luminance_mean": float(gray.mean()), "contrast_std": float(gray.std()),
            "sharpness_laplacian_var": float(detector._cv2.Laplacian(gray, detector._cv2.CV_64F).var()),
            "status": "no_face_detected", "detector_score": None,
            "face_area_fraction": None,
        }
        detections = detector.detect(rgb)
        if not detections:
            results.append(base)
            continue
        selected = detections[0]
        crop = crop_face_square(rgb, selected, margin_ratio=0.0)
        pixels.append(preprocess(crop, tf))
        pending.append({
            **base,
            "status": "prediction_ready",
            "detector_score": float(selected.score),
            "face_area_fraction": float(selected.area / (w * h)),
            "face_width_px": float(selected.width),
            "face_height_px": float(selected.height),
        })
        if len(pixels) >= batch_size:
            flush()
    flush()
    if len(results) != len(rows):
        raise RuntimeError("APPA-REAL inference did not produce one row per image.")
    return results


def infer_supplied_crops(
    rows: list[dict[str, str]], root: Path, model: Any, tf: Any, batch_size: int
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    pixels: list[np.ndarray] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if not pixels:
            return
        for meta, prediction in zip(pending, predict_batch(model, pixels)):
            probabilities = prediction.pop("age_group_probabilities")
            results.append({**meta, **prediction,
                "age_group_probabilities": probabilities,
                "age_group": max(probabilities, key=probabilities.get),
            })
        pixels.clear()
        pending.clear()

    for row in rows:
        path = root / "valid" / f"{row['file_name']}_face.jpg"
        with Image.open(path) as opened:
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
        pixels.append(preprocess(rgb, tf))
        pending.append({"filename": row["file_name"], "age": float(row["real_age"]), "status": "prediction_ready"})
        if len(pixels) >= batch_size:
            flush()
    flush()
    return results


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from age_intelligence.evaluation.age_metrics import age_band, classification_metrics, regression_report

    success = [row for row in rows if row["status"] == "prediction_ready"]
    if not success:
        return {"count": len(rows), "detected": 0, "detection_rate": 0.0, "metrics": None}
    report = regression_report(
        [float(row["age"]) for row in success],
        [float(row["median_age"]) for row in success],
    )
    expected = regression_report(
        [float(row["age"]) for row in success],
        [float(row["expected_age"]) for row in success],
    )
    groups = classification_metrics(
        [age_band(float(row["age"])) for row in success],
        [row["age_group"] for row in success],
    )
    return {
        "count": len(rows),
        "detected": len(success),
        "no_face": len(rows) - len(success),
        "detection_rate": len(success) / len(rows),
        "median_decode_metrics_conditional_on_detection": report,
        "expected_decode_metrics_conditional_on_detection": expected,
        "age_group_from_pmf": groups,
    }


def quality_strata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe natural-image performance across observed input quality/scale bins."""
    success = [row for row in rows if row["status"] == "prediction_ready"]
    specs = (
        ("face_area_fraction", "small_face_q1", 0.25, "low"),
        ("face_area_fraction", "large_face_q4", 0.75, "high"),
        ("luminance_mean", "dark_q1", 0.25, "low"),
        ("luminance_mean", "bright_q4", 0.75, "high"),
        ("sharpness_laplacian_var", "low_sharpness_q1", 0.25, "low"),
        ("detector_score", "low_detector_score_q1", 0.25, "low"),
    )
    output: dict[str, Any] = {}
    for field, name, quantile, direction in specs:
        candidates = [float(r[field]) for r in rows if r.get(field) is not None]
        if not candidates:
            output[name] = {"count": 0, "metrics": None}
            continue
        threshold = float(np.quantile(candidates, quantile))
        selected = [
            r for r in rows if r.get(field) is not None
            and (float(r[field]) <= threshold if direction == "low" else float(r[field]) >= threshold)
        ]
        output[name] = {
            "count": len(selected),
            "threshold": threshold,
            "measurement": field,
            "detected": sum(r["status"] == "prediction_ready" for r in selected),
            "detection_rate": sum(r["status"] == "prediction_ready" for r in selected) / len(selected),
            "median_decode_mae_conditional_on_detection": (
                float(np.mean([abs(float(r["age"]) - float(r["median_age"])) for r in selected if r["status"] == "prediction_ready"]))
                if any(r["status"] == "prediction_ready" for r in selected) else None
            ),
            "note": "APPA-REAL provides no subject IDs; these are image-level descriptive strata.",
        }
    return output


def main() -> None:
    args = parse_args()
    if args.threads < 1 or args.batch_size < 1:
        raise ValueError("Threads and batch size must be positive.")
    for path in (args.dataset_root, args.model_path, args.detector_model_path):
        if not path.exists():
            raise FileNotFoundError(path)
    validation_hash = prepare_validation_manifest(args.dataset_root, args.validation_labels)
    with args.validation_labels.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    import tensorflow as tf

    from age_intelligence.inference.face_detection import YuNetFaceDetector
    from age_intelligence.models import coral_age as _coral_age  # noqa: F401

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))
    model = tf.keras.models.load_model(args.model_path, compile=False)
    detector = YuNetFaceDetector(args.detector_model_path, score_threshold=0.60)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    original_rows = infer_originals(rows, args.dataset_root, detector, model, tf, args.batch_size)
    crop_rows = infer_supplied_crops(rows, args.dataset_root, model, tf, args.batch_size)
    original_index = {row["filename"]: row for row in original_rows}
    crop_index = {row["filename"]: row for row in crop_rows}
    paired = [
        (original_index[name], crop_index[name])
        for name in sorted(original_index)
        if original_index[name]["status"] == "prediction_ready"
    ]
    median_deltas = [float(a["median_age"]) - float(b["median_age"]) for a, b in paired]
    paired_full_mae = [abs(float(a["median_age"]) - float(a["age"])) for a, _ in paired]
    paired_crop_mae = [abs(float(b["median_age"]) - float(a["age"])) for a, b in paired]
    quality = quality_strata(original_rows)

    for filename, result_rows in (("original_full_image.csv", original_rows), ("provided_face_crop.csv", crop_rows)):
        with (args.output_dir / filename).open("w", encoding="utf-8", newline="") as stream:
            fields = [
                "filename", "age", "status", "detector_score", "face_area_fraction",
                "width_px", "height_px", "luminance_mean", "contrast_std",
                "sharpness_laplacian_var", "expected_age", "median_age",
                "raw_interval_lower", "raw_interval_upper", "raw_interval_width", "age_group",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row.get(key) for key in fields} for row in result_rows)

    report = {
        "status": "APPA_REAL_official_validation_only; official_test_files_not_opened",
        "target": "real_age; apparent-age labels are deliberately not used in this comparison",
        "official_validation_manifest_sha256": validation_hash,
        "validation_images": len(rows),
        "subject_identity_metadata_available": False,
        "model_sha256": sha256(args.model_path),
        "detector_model_sha256": sha256(args.detector_model_path),
        "detector_score_threshold": 0.60,
        "crop_margin_ratio": 0.0,
        "original_full_image": summarize(original_rows),
        "provided_face_crop": summarize(crop_rows),
        "paired_full_image_vs_crop": {
            "count": len(paired),
            "paired_detection_fraction_of_validation": len(paired) / len(rows),
            "mean_signed_median_age_difference_years_full_minus_crop": float(np.mean(median_deltas)) if median_deltas else None,
            "mean_absolute_median_age_difference_years": float(np.mean(np.abs(median_deltas))) if median_deltas else None,
            "full_image_median_mae_on_matched_images": float(np.mean(paired_full_mae)) if paired_full_mae else None,
            "provided_crop_median_mae_on_same_images": float(np.mean(paired_crop_mae)) if paired_crop_mae else None,
            "paired_mae_difference_years_full_minus_crop": (
                float(np.mean(paired_full_mae) - np.mean(paired_crop_mae)) if paired_full_mae else None
            ),
            "note": "The official dataset has no identity IDs; paired values are descriptive at image level, with no person-clustered confidence interval.",
        },
        "natural_image_quality_strata": quality,
        "limitations": [
            "Official validation images are used as external development data, not as a final test estimate.",
            "APPA-REAL provides no depicted-person ID; repeated identities and identity-level independence are unknown.",
            "The supplied face crops are a reference preprocessing input, not ground-truth face detections.",
            "Raw CORAL intervals are uncalibrated under this pipeline; widths are descriptive only.",
            "No official APPA-REAL test labels or images are read by this script.",
        ],
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "opencv": detector._cv2.__version__,
        "device": "CPU",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output_dir / "appa_real_validation_robustness.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Local APPA-REAL validation outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
