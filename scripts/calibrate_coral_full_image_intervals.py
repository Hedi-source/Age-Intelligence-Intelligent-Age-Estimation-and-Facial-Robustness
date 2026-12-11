"""Fit age-interval calibration using the frozen full-image pipeline.

Only the fixed 90-identity calibration manifest is accepted as input. The
locked final-test split is neither opened nor predicted by this script.
Coverage printed here is an in-sample fit diagnostic, not an independent
performance estimate. If detection fails, the identity has no interval and
is excluded from interval-score fitting; the failure rate is reported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
FROZEN_CALIBRATION_MANIFEST_SHA256 = "776d8c5a60b20ccaa1f00968c005f72e4298eb7bb5affc5aa97e7243ea259db0"


def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, default=PROJECT_ROOT / "work" / "agedb_calibration" / "calibration_manifest.csv")
    parser.add_argument("--split-metadata", type=Path, default=PROJECT_ROOT / "work" / "agedb_calibration" / "split_metadata.json")
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "artifacts" / "seed_comparison" / "coral_seed_43" / "best_model.keras")
    parser.add_argument("--detector-model-path", type=Path, default=PROJECT_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "age_interval_calibration" / "coral_seed_43_full_image")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_calibration_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"subject_id", "filename", "sha256", "age"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Calibration manifest must contain {sorted(required)}")
    if len({row["subject_id"] for row in rows}) != len(rows):
        raise ValueError("Expected exactly one fixed image per calibration identity.")
    for row in rows:
        if any(not row[key].strip() for key in required):
            raise ValueError("Calibration manifest has a blank required value.")
        age = float(row["age"])
        if not 0.0 <= age <= 120.0:
            raise ValueError("Calibration age lies outside the model's [0, 120] support.")
    return rows


def main() -> None:
    args = args_parser()
    for path in (args.calibration_manifest, args.split_metadata, args.model_path, args.detector_model_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not 0.0 < args.alpha < 1.0 or args.threads < 1:
        raise ValueError("alpha must be in (0, 1) and threads must be positive.")

    import numpy as np
    from age_intelligence.evaluation.interval_calibration import (
        apply_conformal_correction,
        apply_interval_calibration,
        fit_split_conformal_correction,
        interval_metrics,
    )
    from age_intelligence.inference.age_predictor import AgePredictor, AgePredictorConfig

    rows = load_calibration_rows(args.calibration_manifest)
    split_metadata = json.loads(args.split_metadata.read_text(encoding="utf-8"))
    manifest_sha256 = sha256_file(args.calibration_manifest)
    if len(rows) != 90:
        raise ValueError("This frozen protocol requires exactly the 90 reserved calibration identities.")
    if manifest_sha256 != FROZEN_CALIBRATION_MANIFEST_SHA256:
        raise ValueError("Calibration manifest hash differs from the approved fixed 90-identity manifest.")
    if split_metadata.get("calibration_manifest_sha256") != manifest_sha256:
        raise ValueError("Split metadata does not authenticate the supplied calibration manifest.")
    if split_metadata.get("calibration_subjects") != 90 or split_metadata.get("locked_test_subjects") != 362:
        raise ValueError("Split metadata does not match the approved 90/362 subject reservation.")
    predictions: list[dict[str, object]] = []
    predictor = AgePredictor(AgePredictorConfig(
        model_path=args.model_path,
        detector_model_path=args.detector_model_path,
        image_size=128,
        crop_margin_ratio=0.0,
        detector_score_threshold=0.60,
        threads=args.threads,
    ))

    for row in rows:
        relative = Path(row["filename"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe calibration filename: {row['filename']}")
        image_path = args.image_root / relative
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if sha256_file(image_path) != row["sha256"]:
            raise ValueError(f"Image hash mismatch for fixed calibration image: {row['filename']}")
        result = predictor.predict_file(image_path)
        if result["status"] == "prediction_ready":
            lower, upper = result["raw_interval_years"]
        else:
            lower = upper = None
        predictions.append({
            "subject_id": row["subject_id"],
            "filename": row["filename"],
            "true_age": float(row["age"]),
            "status": result["status"],
            "expected_age": result["age_years"],
            "median_age": result["age_years_median"],
            "raw_lower": lower,
            "raw_upper": upper,
            "detector_score": (result["selected_face"] or {}).get("detector_score"),
            "preprocessing_id": result["preprocessing_id"],
        })

    eligible = [row for row in predictions if row["status"] == "prediction_ready"]
    if not eligible:
        raise RuntimeError("YuNet detected no calibration faces; cannot fit intervals.")
    ages = np.asarray([row["true_age"] for row in eligible], dtype=np.float64)
    lower = np.asarray([row["raw_lower"] for row in eligible], dtype=np.float64)
    upper = np.asarray([row["raw_upper"] for row in eligible], dtype=np.float64)
    calibration = fit_split_conformal_correction(
        ages, lower, upper, alpha=args.alpha,
        lower_quantile=args.alpha / 2.0,
        upper_quantile=1.0 - args.alpha / 2.0,
        min_age=0.0, max_age=120.0,
    )
    pre_domain_lower, pre_domain_upper, fallback_count = apply_conformal_correction(
        lower, upper, calibration.correction_years
    )
    final_lower, final_upper, second_fallback_count, empty_count = apply_interval_calibration(
        lower, upper, calibration
    )
    if second_fallback_count != fallback_count:
        raise RuntimeError("Fallback count changed while intersecting the valid-age domain.")
    for i, row in enumerate(eligible):
        row.update({
            "conformal_score": float(max(lower[i] - ages[i], ages[i] - upper[i])),
            "pre_domain_lower": float(pre_domain_lower[i]),
            "pre_domain_upper": float(pre_domain_upper[i]),
            "calibrated_lower": float(final_lower[i]),
            "calibrated_upper": float(final_upper[i]),
            "calibrated_width": float(max(0.0, final_upper[i] - final_lower[i])),
            "support_intersection_empty": bool(final_lower[i] > final_upper[i]),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["subject_id", "filename", "true_age", "status", "expected_age", "median_age",
               "raw_lower", "raw_upper", "detector_score", "preprocessing_id", "conformal_score",
               "pre_domain_lower", "pre_domain_upper", "calibrated_lower",
               "calibrated_upper", "calibrated_width", "support_intersection_empty"]
    with (args.output_dir / "calibration_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(predictions)

    result = {
        "status": "full_image_calibration_fitted; final test not accessed",
        "coverage_is_in_sample_fit_diagnostic": True,
        "pipeline": {
            "preprocessing_id": predictor.preprocessing_id,
            "crop_margin_ratio": 0.0,
            "detector_score_threshold": 0.60,
            "image_size": 128,
            "model_sha256": predictor.model_sha256,
            "detector_model_sha256": predictor.detector_model_sha256,
        },
        "calibration_manifest_sha256": manifest_sha256,
        "split_metadata_sha256": sha256_file(args.split_metadata),
        "split_seed": split_metadata["selection_seed"],
        "python": platform.python_version(),
        "calibration_identities_attempted": len(rows),
        "face_detection_successes": len(eligible),
        "face_detection_failures": len(rows) - len(eligible),
        "interval_fit_scope": "prediction_ready calibration identities; failure rate reported separately",
        "alpha": args.alpha,
        "raw_interval_method": "discrete equal-tailed CORAL PMF quantiles at alpha/2 and 1-alpha/2",
        "raw_metrics_in_sample": interval_metrics(ages, lower, upper, include_wilson_ci=False),
        "correction": {
            "method": "signed split-conformal correction on one score per detected identity",
            **calibration.to_dict(),
            "fallback_count": fallback_count,
        },
        "domain_intersection": {
            "domain": [0, 120],
            "correction_changed": False,
            "metrics_before_intersection_in_sample": interval_metrics(
                ages, pre_domain_lower, pre_domain_upper, include_wilson_ci=False
            ),
            "metrics_after_intersection_in_sample": interval_metrics(
                ages, final_lower, final_upper, include_wilson_ci=False
            ),
            "empty_interval_count": empty_count,
        },
        "locked_test_labels_loaded": False,
        "locked_test_predictions_made": False,
    }
    (args.output_dir / "calibration_metadata.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.output_dir / "calibrator.json").write_text(
        json.dumps(calibration.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"Local artifacts written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
