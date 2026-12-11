"""Evaluate image-quality warning signals with identity-aware risk-coverage curves.

This is a validation-only diagnostic. It does not fit a quality model or select
a deployed abstention threshold. AgeDB uses its fixed one-image-per-identity
robustness sample; APPA-REAL uses official validation prediction rows only.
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

TARGET_COVERAGES = (1.0, 0.9, 0.75, 0.5, 0.25)
FEATURES = {
    "face_detector_score": ("detector_score", "higher_is_better"),
    "face_area_fraction": ("face_area_fraction", "higher_is_better"),
    "face_sharpness": ("sharpness_laplacian_var", "higher_is_better"),
    "face_contrast": ("contrast_std", "higher_is_better"),
    "brightness_near_median": ("luminance_mean", "near_median_is_better"),
    "raw_interval_width": ("raw_interval_width", "lower_is_better"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agedb-image-root", type=Path, required=True)
    parser.add_argument(
        "--agedb-predictions", type=Path,
        default=PROJECT_ROOT / "artifacts" / "agedb_robustness" / "predictions_original.csv",
    )
    parser.add_argument(
        "--agedb-selection", type=Path,
        default=PROJECT_ROOT / "artifacts" / "agedb_robustness" / "selection_manifest.csv",
    )
    parser.add_argument(
        "--appa-predictions", type=Path,
        default=PROJECT_ROOT / "artifacts" / "appa_real_validation_full_image" / "original_full_image.csv",
    )
    parser.add_argument(
        "--detector-model-path", type=Path,
        default=PROJECT_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "artifacts" / "quality_abstention",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def agedb_quality_features(
    image_root: Path,
    selected_rows: list[dict[str, str]],
    detector_path: Path,
) -> dict[str, dict[str, float]]:
    """Measure quality on the selected face-chip images without reading other manifests."""
    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square

    detector = YuNetFaceDetector(detector_path, score_threshold=0.60)
    output: dict[str, dict[str, float]] = {}
    for row in selected_rows:
        path = image_root / row["filename"]
        with Image.open(path) as opened:
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
        gray_full = detector._cv2.cvtColor(rgb, detector._cv2.COLOR_RGB2GRAY)
        detections = detector.detect(rgb)
        if not detections:
            continue
        face = detections[0]
        crop = crop_face_square(rgb, face, margin_ratio=0.0)
        gray_crop = detector._cv2.cvtColor(crop, detector._cv2.COLOR_RGB2GRAY)
        h, w = rgb.shape[:2]
        output[row["filename"]] = {
            "detector_score": float(face.score),
            "face_area_fraction": float(face.area / (w * h)),
            "sharpness_laplacian_var": float(detector._cv2.Laplacian(gray_crop, detector._cv2.CV_64F).var()),
            "contrast_std": float(gray_crop.std()),
            "luminance_mean": float(gray_crop.mean()),
            "face_width_px": float(face.width),
            "face_height_px": float(face.height),
            "source_image_luminance_mean": float(gray_full.mean()),
        }
    return output


def _safe_number(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def prepare_dataset(
    rows: list[dict[str, Any]],
    source: str,
    feature_sources: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        try:
            true_age = float(row.get("age", row.get("true_age")))
        except (TypeError, ValueError):
            continue
        status = row.get("status", "prediction_ready")
        try:
            predicted_age = float(row["median_age"]) if status == "prediction_ready" else None
        except (TypeError, ValueError, KeyError):
            predicted_age = None
        item: dict[str, Any] = {
            "subject_id": row.get("subject_id") or row.get("filename"),
            "filename": row.get("filename", ""),
            "age": true_age,
            "age_group": age_band_name(true_age),
            "predicted_age": predicted_age,
            "absolute_error": abs(predicted_age - true_age) if predicted_age is not None else None,
            "detected": status == "prediction_ready" and predicted_age is not None,
            "source": source,
        }
        for feature, (column, _) in FEATURES.items():
            raw_key = (feature_sources or {}).get(feature, column)
            item[feature] = _safe_number(row, raw_key)
        # Full-frame APPA-REAL intensity/sharpness do not measure the actual
        # model crop; these remain only proxy signals for that dataset.
        output.append(item)
    return output


def age_band_name(age: float) -> str:
    if 0 <= age <= 12:
        return "0-12"
    if 13 <= age <= 19:
        return "13-19"
    if 20 <= age <= 39:
        return "20-39"
    if 40 <= age <= 59:
        return "40-59"
    if 60 <= age <= 120:
        return "60+"
    return "out_of_range"


def bootstrap_mean_ci(values: np.ndarray, replicates: int, seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(values), size=(replicates, len(values)))
    means = values[sampled].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return [float(low), float(high)]


def paired_risk_delta_ci(
    detected: list[dict[str, Any]],
    accepted_ids: set[str],
    replicates: int,
    seed: int,
) -> list[float] | None:
    """Bootstrap selective-risk minus full-risk with the same sampled units."""
    if len(detected) < 2 or not accepted_ids:
        return None
    errors = np.asarray([float(x["absolute_error"]) for x in detected], dtype=np.float64)
    keep = np.asarray([str(x["subject_id"]) in accepted_ids for x in detected], dtype=bool)
    rng = np.random.default_rng(seed)
    n = len(detected)
    batches: list[np.ndarray] = []
    for start in range(0, replicates, 256):
        batch_size = min(256, replicates - start)
        samples = rng.integers(0, n, size=(batch_size, n))
        sampled_errors = errors[samples]
        sampled_keep = keep[samples]
        accepted_counts = sampled_keep.sum(axis=1)
        selective_means = np.divide(
            np.where(sampled_keep, sampled_errors, 0.0).sum(axis=1),
            accepted_counts,
            out=np.full(batch_size, np.nan, dtype=np.float64),
            where=accepted_counts > 0,
        )
        batches.append(selective_means - sampled_errors.mean(axis=1))
    differences = np.concatenate(batches)
    finite = differences[np.isfinite(differences)]
    if not len(finite):
        return None
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)]


def _risk_summary(
    accepted: list[dict[str, Any]],
    total_rows: int,
    all_subjects: list[dict[str, Any]],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    errors = np.asarray([float(x["absolute_error"]) for x in accepted], dtype=np.float64)
    subjects = sorted({str(x["subject_id"]) for x in accepted})
    per_subject = {
        subject: float(np.mean([r["absolute_error"] for r in accepted if str(r["subject_id"]) == subject]))
        for subject in subjects
    }
    subject_errors = np.asarray(list(per_subject.values()), dtype=np.float64)
    age_groups: dict[str, Any] = {}
    for group in ("0-12", "13-19", "20-39", "40-59", "60+"):
        all_group = [x for x in all_subjects if x["age_group"] == group]
        accepted_group = [x for x in accepted if x["age_group"] == group]
        age_groups[group] = {
            "n_total": len(all_group),
            "n_accepted": len(accepted_group),
            "acceptance_rate": len(accepted_group) / len(all_group) if all_group else None,
            "mae_years": float(np.mean([x["absolute_error"] for x in accepted_group])) if accepted_group else None,
        }
    return {
        "accepted_count": len(accepted),
        "total_count_including_no_face": total_rows,
        "coverage_of_all_inputs": len(accepted) / total_rows if total_rows else None,
        "optional_rejection_rate_among_detected": (
            1.0 - (len(accepted) / sum(x["detected"] for x in all_subjects))
            if any(x["detected"] for x in all_subjects) else None
        ),
        "mae_years": float(errors.mean()) if len(errors) else None,
        "p90_absolute_error_years": float(np.quantile(errors, 0.90)) if len(errors) else None,
        "subject_macro_mae_years": float(subject_errors.mean()) if len(subject_errors) else None,
        "subject_macro_mae_bootstrap_95pct_ci": bootstrap_mean_ci(subject_errors, replicates, seed),
        "age_group_performance": age_groups,
    }


def score_value(row: dict[str, Any], feature: str, direction: str, median: float) -> float | None:
    value = row.get(feature)
    if value is None:
        return None
    if direction == "near_median_is_better":
        return -abs(float(value) - median)
    if direction == "lower_is_better":
        return -float(value)
    return float(value)


def risk_coverage(
    rows: list[dict[str, Any]], replicates: int, seed: int
) -> dict[str, Any]:
    detected = [r for r in rows if r["detected"]]
    output: dict[str, Any] = {
        "no_face_operational_rejection_count": len(rows) - len(detected),
        "no_face_operational_rejection_rate": (len(rows) - len(detected)) / len(rows) if rows else None,
        "maximum_age_prediction_coverage_of_all_inputs": len(detected) / len(rows) if rows else None,
        "all_detected_baseline": _risk_summary(detected, len(rows), rows, replicates, seed),
        "curves": {},
    }
    for feature_idx, (feature, (_, direction)) in enumerate(FEATURES.items()):
        vals = [float(x[feature]) for x in detected if x.get(feature) is not None]
        if len(vals) < 2:
            continue
        median = float(np.median(vals))
        ranked = [
            (score_value(x, feature, direction, median), str(x["filename"]), x)
            for x in detected if x.get(feature) is not None
        ]
        ranked.sort(key=lambda z: (z[0], z[1]), reverse=True)
        curve = []
        for fraction_idx, target in enumerate(TARGET_COVERAGES):
            count = max(1, int(np.ceil(target * len(ranked))))
            accepted = [x[2] for x in ranked[:count]]
            accepted_ids = {str(x["subject_id"]) for x in accepted}
            detected_mae = float(np.mean([x["absolute_error"] for x in detected]))
            accepted_mae = float(np.mean([x["absolute_error"] for x in accepted]))
            curve.append({
                "target_fraction_of_detected_retained": target,
                "actual_coverage_of_all_inputs": len(accepted) / len(rows) if rows else None,
                "accepted_count": len(accepted),
                "rejected_after_detection_count": len(detected) - len(accepted),
                "warning_or_abstention_rate_among_detected": 1.0 - len(accepted) / len(detected),
                "mae_change_vs_all_detected_years": accepted_mae - detected_mae,
                "paired_bootstrap_ci_mae_change_vs_all_detected_years": paired_risk_delta_ci(
                    detected, accepted_ids, replicates,
                    seed + feature_idx * 17 + fraction_idx,
                ),
                **_risk_summary(accepted, len(rows), rows, replicates, seed + feature_idx * 17 + fraction_idx),
            })
        output["curves"][feature] = {
            "ranking_direction": direction,
            "feature_median_for_near_median_ranking": median if direction == "near_median_is_better" else None,
            "curve": curve,
        }
    return output


def main() -> None:
    args = parse_args()
    for path in (args.agedb_image_root, args.agedb_predictions, args.agedb_selection, args.appa_predictions, args.detector_model_path):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.bootstrap_replicates < 1000:
        raise ValueError("Use at least 1,000 bootstrap replicates.")

    agedb_predictions = read_csv(args.agedb_predictions)
    selection = read_csv(args.agedb_selection)
    prediction_by_filename = {r["filename"]: r for r in agedb_predictions}
    if len(selection) != 115 or len({r["subject_id"] for r in selection}) != 115:
        raise ValueError("Expected the fixed AgeDB robustness selection of one image per 115 identities.")
    selected_prediction_rows = []
    for chosen in selection:
        pred = prediction_by_filename.get(chosen["filename"])
        if pred is None or pred["subject_id"] != chosen["subject_id"]:
            raise ValueError("AgeDB selection manifest does not match validation predictions.")
        image_path = args.agedb_image_root / chosen["filename"]
        if sha256(image_path) != chosen["image_sha256"]:
            raise ValueError(f"Selected AgeDB image hash mismatch: {chosen['filename']}")
        selected_prediction_rows.append(pred)

    agedb_features = agedb_quality_features(args.agedb_image_root, selection, args.detector_model_path)
    agedb_merged: list[dict[str, Any]] = []
    for row in selected_prediction_rows:
        merged = dict(row)
        merged.update(agedb_features.get(row["filename"], {}))
        # The image-level quality measurements on AgeDB face chips are the image
        # supplied to detection; use crop metrics above for luminance/contrast/blur.
        agedb_merged.append(merged)
    agedb_rows = prepare_dataset(agedb_merged, "AgeDB_validation")

    appa_raw = read_csv(args.appa_predictions)
    appa_rows = prepare_dataset(
        appa_raw, "APPA_REAL_validation",
        feature_sources={
            "face_sharpness": "sharpness_laplacian_var",
            "face_contrast": "contrast_std",
            "brightness_near_median": "luminance_mean",
        },
    )

    report = {
        "status": "validation_only_diagnostic; no_quality_threshold_fitted; no_calibration_or_locked_test_accessed",
        "purpose": "Measure whether observable image signals rank age errors usefully before proposing warnings or optional abstention.",
        "model": "CORAL MobileNetV2 seed 43, YuNet detector, 0% crop margin, 128x128 input",
        "primary_unit": "AgeDB one fixed image per identity (n=115); APPA-REAL is image-level because subject IDs are unavailable.",
        "feature_definitions": {
            "face_detector_score": "YuNet score; detector success is a hard pipeline failure, not age confidence.",
            "face_area_fraction": "Detected face bounding-box area divided by source image area.",
            "face_sharpness": "Variance of Laplacian on the model crop for AgeDB; full-frame measurement from the existing APPA validation export.",
            "face_contrast": "Grayscale standard deviation on the model crop for AgeDB; full-frame measurement from the existing APPA validation export.",
            "brightness_near_median": "Rank images nearer the within-dataset median grayscale mean first; descriptive ranking only, not a physical warning threshold.",
            "raw_interval_width": "Uncalibrated CORAL 5th–95th percentile width; evaluated as a candidate score, not presumed reliable.",
        },
        "selection": {
            "target_coverage_levels": list(TARGET_COVERAGES),
            "ranking_based_only_on_observed_feature_not_age_error": True,
            "no_cutoff_selected": True,
            "age_group_bins": ["0-12", "13-19", "20-39", "40-59", "60+"],
            "age_group_error_is_computed_on_accepted_cases_and_acceptance_rate_is_reported_per_group": True,
        },
        "agedb": {
            "source_prediction_sha256": sha256(args.agedb_predictions),
            "selection_manifest_sha256": sha256(args.agedb_selection),
            "selected_image_count": len(selection),
            "selected_image_hashes_verified": True,
            "risk_coverage": risk_coverage(agedb_rows, args.bootstrap_replicates, args.bootstrap_seed),
        },
        "appa_real": {
            "source_prediction_sha256": sha256(args.appa_predictions),
            "input_count": len(appa_rows),
            "subject_ids_available": False,
            "risk_coverage": risk_coverage(appa_rows, args.bootstrap_replicates, args.bootstrap_seed + 1000),
        },
        "limitations": [
            "AgeDB validation has informed previous model/preprocessing selection; these risk-coverage curves are development diagnostics, not independent guarantees.",
            "Only 115 AgeDB identities are available here, and the 0-12 band is absent; per-band estimates there are unavailable.",
            "APPA-REAL validation has no subject IDs; repeated people and cluster dependence cannot be excluded.",
            "APPA-REAL image-quality columns are full-frame indicators, while the age model receives a face crop; they are imperfect proxies for crop quality.",
            "No labeled natural dataset here supplies ground-truth glasses, occlusion, pose, lighting, or blur categories; synthetic stress tests remain distinct.",
            "A validation risk-coverage curve is not a distribution-free guarantee. Any deployed threshold would require an independent, predeclared policy-calibration protocol.",
        ],
        "bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            "AgeDB_resampling_unit": "identity; each selected identity contributes one image",
            "APPA_REAL_resampling": "image-level bootstrap only and therefore descriptive, not a person-level confidence interval",
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "quality_abstention_summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Local quality/abstention report: {path.resolve()}")


if __name__ == "__main__":
    main()
