"""Analyze age progression and prediction consistency across AgeDB validation images.

Only the existing 115-identity validation predictions and their listed images
are read. Calibration and locked-test manifests/predictions are never accepted
as inputs. No model fitting or neural-network inference is performed.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

AGE_BANDS = ((0, 12, "0-12"), (13, 19, "13-19"), (20, 39, "20-39"), (40, 59, "40-59"), (60, 120, "60+"))
AGE_GAP_BANDS = ((0.0, 0.0, "same_recorded_age"), (0.0, 2.0, "0_to_2_years"), (2.0, 5.0, "over_2_to_5_years"), (5.0, float("inf"), "over_5_years"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument(
        "--face-chip-predictions", type=Path,
        default=PROJECT_ROOT / "artifacts" / "seed_comparison" / "coral_seed_43" / "agedb_validation_predictions.csv",
    )
    parser.add_argument(
        "--full-image-predictions", type=Path,
        default=PROJECT_ROOT / "artifacts" / "crop_margin_validation" / "predictions_margin_0p000.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "artifacts" / "agedb_age_consistency",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_file(path)


def age_band(age: float) -> str:
    for low, high, name in AGE_BANDS:
        if low <= age <= high:
            return name
    return "out_of_range"


def image_quality(path: Path, cv2: Any) -> dict[str, float | int]:
    with Image.open(path) as opened:
        rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "image_width_px": width,
        "image_height_px": height,
        "image_area_px": width * height,
        "luminance_mean": float(gray.mean()),
        "contrast_std": float(gray.std()),
        "sharpness_laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "image_sha256": sha256_file(path),
    }


def bootstrap_mean_ci(values: list[float], replicates: int, seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    batch_results: list[np.ndarray] = []
    for start in range(0, replicates, 512):
        size = min(512, replicates - start)
        indices = rng.integers(0, len(data), size=(size, len(data)))
        batch_results.append(data[indices].mean(axis=1))
    low, high = np.quantile(np.concatenate(batch_results), [0.025, 0.975])
    return [float(low), float(high)]


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        sorted_ranks[start:end] = (start + 1 + end) / 2.0
        start = end
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    x_ranks, y_ranks = average_ranks(x), average_ranks(y)
    if np.ptp(x_ranks) == 0 or np.ptp(y_ranks) == 0:
        return float("nan")
    return float(np.corrcoef(x_ranks, y_ranks)[0, 1])


def summarize_values(values: list[float], identity_values: list[float], replicates: int, seed: int) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "pair_count": int(arr.size),
        "identity_count": len(identity_values),
        "pair_weighted_mean_years": float(arr.mean()) if arr.size else None,
        "pair_weighted_median_years": float(np.median(arr)) if arr.size else None,
        "pair_weighted_p90_years": float(np.quantile(arr, 0.90)) if arr.size else None,
        "identity_macro_mean_years": float(np.mean(identity_values)) if identity_values else None,
        "identity_bootstrap_95pct_ci_years": bootstrap_mean_ci(identity_values, replicates, seed),
    }


def pair_measurements(images: list[dict[str, Any]], prediction_key: str):
    detected = [row for row in images if row.get(prediction_key) is not None]
    ordered = sorted(detected, key=lambda row: (float(row["true_age"]), row["filename"]))
    for first, second in itertools.combinations(ordered, 2):
        true_gap = float(second["true_age"]) - float(first["true_age"])
        pred_gap = float(second[prediction_key]) - float(first[prediction_key])
        residual_first = float(first[prediction_key]) - float(first["true_age"])
        residual_second = float(second[prediction_key]) - float(second["true_age"])
        if np.isclose(true_gap, 0.0):
            gap_band = "same_recorded_age"
            progression_error = abs(pred_gap)
        elif true_gap <= 2.0:
            gap_band = "0_to_2_years"
            progression_error = abs(pred_gap - true_gap)
        elif true_gap <= 5.0:
            gap_band = "over_2_to_5_years"
            progression_error = abs(pred_gap - true_gap)
        else:
            gap_band = "over_5_years"
            progression_error = abs(pred_gap - true_gap)
        dscore_diff = (
            abs(float(first["detector_score"]) - float(second["detector_score"]))
            if first.get("detector_score") is not None and second.get("detector_score") is not None else None
        )
        yield (
            gap_band,
            float(progression_error),
            abs(pred_gap),
            abs(residual_second - residual_first),
            abs(float(first["luminance_mean"]) - float(second["luminance_mean"])),
            abs(float(first["sharpness_laplacian_var"]) - float(second["sharpness_laplacian_var"])),
            dscore_diff,
        )


def pair_rows(images: list[dict[str, Any]], prediction_key: str) -> list[dict[str, Any]]:
    """Materialize pair details only for small unit-test examples."""
    ordered = sorted(
        [row for row in images if row.get(prediction_key) is not None],
        key=lambda row: (float(row["true_age"]), row["filename"]),
    )
    output: list[dict[str, Any]] = []
    for first, second in itertools.combinations(ordered, 2):
        true_gap = float(second["true_age"]) - float(first["true_age"])
        pred_gap = float(second[prediction_key]) - float(first[prediction_key])
        if np.isclose(true_gap, 0.0):
            gap_band, progression_error = "same_recorded_age", abs(pred_gap)
        elif true_gap <= 2.0:
            gap_band, progression_error = "0_to_2_years", abs(pred_gap - true_gap)
        elif true_gap <= 5.0:
            gap_band, progression_error = "over_2_to_5_years", abs(pred_gap - true_gap)
        else:
            gap_band, progression_error = "over_5_years", abs(pred_gap - true_gap)
        residual_first = float(first[prediction_key]) - float(first["true_age"])
        residual_second = float(second[prediction_key]) - float(second["true_age"])
        output.append({
            "subject_id": first["subject_id"],
            "first_filename": first["filename"],
            "second_filename": second["filename"],
            "true_age_gap_years": true_gap,
            "predicted_age_gap_years": pred_gap,
            "signed_progression_error_years": pred_gap - true_gap,
            "progression_error_years": float(progression_error),
            "residual_difference_years": abs(residual_second - residual_first),
            "absolute_prediction_shift_years": abs(pred_gap),
            "age_gap_band": gap_band,
            "mean_pair_luminance_difference": abs(float(first["luminance_mean"]) - float(second["luminance_mean"])),
            "mean_pair_sharpness_difference": abs(float(first["sharpness_laplacian_var"]) - float(second["sharpness_laplacian_var"])),
            "mean_pair_detector_score_difference": (
                abs(float(first["detector_score"]) - float(second["detector_score"]))
                if first.get("detector_score") is not None and second.get("detector_score") is not None else None
            ),
        })
    return output


def per_identity_summary(images: list[dict[str, Any]], prediction_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in images:
        grouped.setdefault(str(row["subject_id"]), []).append(row)
    output = []
    for subject, group in sorted(grouped.items()):
        age_values = [float(x["true_age"]) for x in group]
        scored = [x for x in group if x.get(prediction_key) is not None]
        residuals = [float(x[prediction_key]) - float(x["true_age"]) for x in scored]
        pair_errors: list[float] = []
        same_age_spreads: list[float] = []
        pair_errors_gap_le_2: list[float] = []
        pair_errors_gap_le_5: list[float] = []
        lum_diffs: list[float] = []
        sharp_diffs: list[float] = []
        score_diffs: list[float] = []
        for age_band_name, pair_error, _pred_shift, _resid_diff, lum_diff, sharp_diff, score_diff in pair_measurements(group, prediction_key):
            pair_errors.append(pair_error)
            if age_band_name == "same_recorded_age":
                same_age_spreads.append(pair_error)
                pair_errors_gap_le_2.append(pair_error)
                pair_errors_gap_le_5.append(pair_error)
            elif age_band_name == "0_to_2_years":
                pair_errors_gap_le_2.append(pair_error)
                pair_errors_gap_le_5.append(pair_error)
            elif age_band_name == "over_2_to_5_years":
                pair_errors_gap_le_5.append(pair_error)
            lum_diffs.append(lum_diff)
            sharp_diffs.append(sharp_diff)
            if score_diff is not None:
                score_diffs.append(score_diff)
        output.append({
            "subject_id": subject,
            "image_count": len(group),
            "detected_count": len(scored),
            "failed_detection_count": len(group) - len(scored),
            "min_recorded_age": min(age_values),
            "max_recorded_age": max(age_values),
            "true_age_span_years": max(age_values) - min(age_values),
            "prediction_count": len(scored),
            "predicted_min_age": min(float(x[prediction_key]) for x in scored) if scored else None,
            "predicted_max_age": max(float(x[prediction_key]) for x in scored) if scored else None,
            "predicted_age_span_years": (
                max(float(x[prediction_key]) for x in scored) - min(float(x[prediction_key]) for x in scored)
                if scored else None
            ),
            "within_identity_mae_years": float(np.mean(np.abs(residuals))) if residuals else None,
            "within_identity_residual_sd_years": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else None,
            "pair_count": len(pair_errors),
            "mean_age_change_tracking_error_years": float(np.mean(pair_errors)) if pair_errors else None,
            "mean_same_recorded_age_prediction_spread_years": float(np.mean(same_age_spreads)) if same_age_spreads else None,
            "mean_pair_error_true_gap_le_2_years": float(np.mean(pair_errors_gap_le_2)) if pair_errors_gap_le_2 else None,
            "mean_pair_error_true_gap_le_5_years": float(np.mean(pair_errors_gap_le_5)) if pair_errors_gap_le_5 else None,
            "mean_luminance": float(np.mean([x["luminance_mean"] for x in group])),
            "within_identity_luminance_sd": float(np.std([x["luminance_mean"] for x in group], ddof=1)) if len(group) > 1 else None,
            "mean_sharpness": float(np.mean([x["sharpness_laplacian_var"] for x in group])),
            "within_identity_sharpness_sd": float(np.std([x["sharpness_laplacian_var"] for x in group], ddof=1)) if len(group) > 1 else None,
            "mean_detector_score": float(np.mean([float(x["detector_score"]) for x in scored if x.get("detector_score") is not None])) if any(x.get("detector_score") is not None for x in scored) else None,
            "within_identity_detector_score_sd": float(np.std([float(x["detector_score"]) for x in scored if x.get("detector_score") is not None], ddof=1)) if sum(x.get("detector_score") is not None for x in scored) > 1 else None,
            "mean_image_area_px": float(np.mean([x["image_area_px"] for x in group])),
            "within_identity_image_area_sd": float(np.std([x["image_area_px"] for x in group], ddof=1)) if len(group) > 1 else None,
            "mean_pair_luminance_difference": float(np.mean(lum_diffs)) if lum_diffs else None,
            "mean_pair_sharpness_difference": float(np.mean(sharp_diffs)) if sharp_diffs else None,
            "mean_pair_detector_score_difference": float(np.mean(score_diffs)) if score_diffs else None,
        })
    return output


def correlation_report(subject_rows: list[dict[str, Any]], error_field: str, seed: int, replicates: int = 2000) -> dict[str, Any]:
    signals = {
        "mean_sharpness": "mean_sharpness",
        "within_identity_sharpness_variability": "within_identity_sharpness_sd",
        "within_identity_luminance_variability": "within_identity_luminance_sd",
        "within_identity_detector_score_variability": "within_identity_detector_score_sd",
        "within_identity_image_area_variability": "within_identity_image_area_sd",
        "mean_detector_score": "mean_detector_score",
        "mean_luminance": "mean_luminance",
    }
    output: dict[str, Any] = {}
    for label, key in signals.items():
        pairs = [
            (float(row[key]), float(row[error_field]), str(row["subject_id"]))
            for row in subject_rows
            if row.get(key) is not None and row.get(error_field) is not None
        ]
        if len(pairs) < 5:
            output[label] = {"identity_count": len(pairs), "spearman_rho": None, "identity_bootstrap_95pct_ci": None}
            continue
        x = np.asarray([p[0] for p in pairs], dtype=np.float64)
        y = np.asarray([p[1] for p in pairs], dtype=np.float64)
        rho = spearman_rho(x, y)
        # Cluster bootstrap: each row is one identity. Recompute the correlation
        # over identity pairs rather than treating image pairs as independent.
        rng = np.random.default_rng(seed)
        boot = []
        for start in range(0, replicates, 256):
            size = min(256, replicates - start)
            ids = rng.integers(0, len(pairs), size=(size, len(pairs)))
            for index_set in ids:
                bx, by = x[index_set], y[index_set]
                if np.ptp(bx) > 0 and np.ptp(by) > 0:
                    boot.append(spearman_rho(bx, by))
        ci = [float(v) for v in np.quantile(boot, [0.025, 0.975])] if boot else None
        output[label] = {"identity_count": len(pairs), "spearman_rho": rho, "identity_bootstrap_95pct_ci": ci}
    return output


def summarize_pipeline(
    name: str,
    images: list[dict[str, Any]],
    subject_summaries: list[dict[str, Any]],
    prediction_key: str,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    successful = [row for row in images if row.get(prediction_key) is not None]
    total_subjects = len({str(row["subject_id"]) for row in images})
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in images:
        groups.setdefault(str(row["subject_id"]), []).append(row)
    all_pair_errors: list[float] = []
    by_band_values: dict[str, list[float]] = {label: [] for _, _, label in AGE_GAP_BANDS}
    by_band_identity: dict[str, dict[str, list[float]]] = {label: {} for _, _, label in AGE_GAP_BANDS}
    identity_pair_means: list[float] = []
    for subject, group in groups.items():
        local_all: list[float] = []
        for band, error, _pred_shift, _resid_diff, _lum_diff, _sharp_diff, _score_diff in pair_measurements(group, prediction_key):
            all_pair_errors.append(error)
            local_all.append(error)
            by_band_values[band].append(error)
            by_band_identity[band].setdefault(subject, []).append(error)
        if local_all:
            identity_pair_means.append(float(np.mean(local_all)))
    gap_summary = {}
    for low, high, label in AGE_GAP_BANDS:
        gap_summary[label] = summarize_values(
            by_band_values[label],
            [float(np.mean(v)) for v in by_band_identity[label].values()],
            bootstrap_replicates,
            bootstrap_seed + int(low * 10) + int((high if np.isfinite(high) else 99) * 3),
        ) | {"true_age_gap_range_years": [low, high if np.isfinite(high) else None]}

    errors = [abs(float(row[prediction_key]) - float(row["true_age"])) for row in successful]
    by_age = {}
    for low, high, label in AGE_BANDS:
        band = [row for row in successful if low <= float(row["true_age"]) <= high]
        by_age[label] = {
            "image_count": len(band),
            "identity_count": len({str(row["subject_id"]) for row in band}),
            "mae_years": float(np.mean([abs(float(row[prediction_key]) - float(row["true_age"])) for row in band])) if band else None,
        }

    identity_maes = [float(row["within_identity_mae_years"]) for row in subject_summaries if row.get("within_identity_mae_years") is not None]
    identity_residual_sds = [float(row["within_identity_residual_sd_years"]) for row in subject_summaries if row.get("within_identity_residual_sd_years") is not None]
    return {
        "pipeline": name,
        "image_count": len(images),
        "detected_image_count": len(successful),
        "no_prediction_count": len(images) - len(successful),
        "detection_rate": len(successful) / len(images) if images else None,
        "identity_count": total_subjects,
        "identity_image_count_distribution": {
            "min": min(sum(1 for row in images if row["subject_id"] == subject) for subject in {r["subject_id"] for r in images}),
            "median": float(np.median([sum(1 for row in images if row["subject_id"] == subject) for subject in {r["subject_id"] for r in images}])),
            "max": max(sum(1 for row in images if row["subject_id"] == subject) for subject in {r["subject_id"] for r in images}),
        } if images else None,
        "absolute_error_years": {
            "image_weighted_mae": float(np.mean(errors)) if errors else None,
            "identity_macro_mae": float(np.mean(identity_maes)) if identity_maes else None,
            "identity_macro_mae_bootstrap_95pct_ci": bootstrap_mean_ci(identity_maes, bootstrap_replicates, bootstrap_seed),
            "identity_macro_within_person_residual_sd": float(np.mean(identity_residual_sds)) if identity_residual_sds else None,
        },
        "per_recorded_age_band": by_age,
        "true_age_span_per_identity_years": {
            "median": float(np.median([float(row["true_age_span_years"]) for row in subject_summaries])),
            "p90": float(np.quantile([float(row["true_age_span_years"]) for row in subject_summaries], 0.90)),
            "max": float(max(float(row["true_age_span_years"]) for row in subject_summaries)),
        },
        "all_within_identity_pairs": summarize_values(
            all_pair_errors, identity_pair_means,
            bootstrap_replicates, bootstrap_seed + 20,
        ),
        "pairwise_error_by_true_age_gap": gap_summary,
        "same_recorded_age_prediction_spread": gap_summary["same_recorded_age"],
        "quality_association_with_identity_pairwise_error": correlation_report(
            subject_summaries, "mean_age_change_tracking_error_years", bootstrap_seed + 7
        ),
        "quality_association_with_within_person_residual_sd": correlation_report(
            subject_summaries, "within_identity_residual_sd_years", bootstrap_seed + 17
        ),
        "quality_association_with_same_recorded_age_spread": correlation_report(
            subject_summaries, "mean_same_recorded_age_prediction_spread_years", bootstrap_seed + 27
        ),
        "quality_association_with_pair_error_true_gap_le_2_years": correlation_report(
            subject_summaries, "mean_pair_error_true_gap_le_2_years", bootstrap_seed + 37
        ),
        "note": "Identity-clustered analysis; pairs are not treated as independent observations.",
    }


def paired_identity_difference(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    field: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    left = {str(row["subject_id"]): row.get(field) for row in left_rows}
    right = {str(row["subject_id"]): row.get(field) for row in right_rows}
    differences = [
        float(right[subject]) - float(left[subject])
        for subject in sorted(left.keys() & right.keys())
        if left[subject] is not None and right[subject] is not None
    ]
    return {
        "identity_count": len(differences),
        "mean_full_image_minus_face_chip": float(np.mean(differences)) if differences else None,
        "identity_bootstrap_95pct_ci": bootstrap_mean_ci(differences, replicates, seed),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    for path in (args.image_root, args.face_chip_predictions, args.full_image_predictions):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.bootstrap_replicates < 1000:
        raise ValueError("Use at least 1,000 bootstrap replicates.")

    chips = read_csv(args.face_chip_predictions)
    full = read_csv(args.full_image_predictions)
    key = lambda row: (row["subject_id"], row["filename"])
    if len(chips) != 3406 or len(full) != 3406:
        raise ValueError(f"Expected the fixed 3,406-image AgeDB validation split, got {len(chips)} and {len(full)} rows.")
    if len({key(row) for row in chips}) != len(chips) or len({key(row) for row in full}) != len(full):
        raise ValueError("Duplicate identity/filename rows in source prediction files.")
    chip_by_key, full_by_key = {key(row): row for row in chips}, {key(row): row for row in full}
    if set(chip_by_key) != set(full_by_key):
        raise ValueError("The two validation prediction files do not contain the same identity/image records.")

    import cv2

    merged: list[dict[str, Any]] = []
    for identity_filename in sorted(chip_by_key):
        chip_row, full_row = chip_by_key[identity_filename], full_by_key[identity_filename]
        true_age_chip = float(chip_row["true_age"])
        true_age_full = float(full_row["age"])
        if not np.isclose(true_age_chip, true_age_full):
            raise ValueError(f"Age label mismatch for {identity_filename}.")
        path = args.image_root / identity_filename[1]
        if Path(identity_filename[1]).name != identity_filename[1] or not path.is_file():
            raise ValueError(f"Missing or unsafe validation image name: {identity_filename[1]}")
        quality = image_quality(path, cv2)
        merged.append({
            "subject_id": identity_filename[0],
            "filename": identity_filename[1],
            "true_age": true_age_chip,
            "age_band": age_band(true_age_chip),
            "chip_median_age": float(chip_row["median_age"]),
            "chip_expected_age": float(chip_row["expected_age"]),
            "full_median_age": float(full_row["median_age"]) if full_row["status"] == "prediction_ready" else None,
            "full_expected_age": float(full_row["expected_age"]) if full_row["status"] == "prediction_ready" else None,
            "detector_score": float(full_row["detector_score"]) if full_row.get("detector_score") else None,
            "status": full_row["status"],
            **quality,
        })

    identities = {str(row["subject_id"]) for row in merged}
    if len(identities) != 115:
        raise ValueError(f"Expected 115 validation identities, got {len(identities)}.")

    chip_subjects = per_identity_summary(merged, "chip_median_age")
    full_subjects = per_identity_summary(merged, "full_median_age")

    # No raw pair table is necessary for the report, but a compact identity
    # table makes the per-person calculations auditable and reproducible.
    chip_summary = summarize_pipeline(
        "pre-cropped AgeDB face chips", merged, chip_subjects, "chip_median_age",
        args.bootstrap_replicates, args.bootstrap_seed,
    )
    full_summary = summarize_pipeline(
        "full image -> YuNet -> zero-margin crop", merged, full_subjects, "full_median_age",
        args.bootstrap_replicates, args.bootstrap_seed + 100,
    )
    common_detected = [row for row in merged if row["full_median_age"] is not None]
    chip_common_subjects = per_identity_summary(common_detected, "chip_median_age")
    full_common_subjects = per_identity_summary(common_detected, "full_median_age")
    paired_pipeline = {
        "matched_detected_image_count": len(common_detected),
        "identity_clustered_differences": {
            "identity_macro_mae_years": paired_identity_difference(
                chip_common_subjects, full_common_subjects, "within_identity_mae_years",
                args.bootstrap_replicates, args.bootstrap_seed + 301,
            ),
            "mean_within_person_residual_sd_years": paired_identity_difference(
                chip_common_subjects, full_common_subjects, "within_identity_residual_sd_years",
                args.bootstrap_replicates, args.bootstrap_seed + 302,
            ),
            "mean_age_change_tracking_error_years": paired_identity_difference(
                chip_common_subjects, full_common_subjects, "mean_age_change_tracking_error_years",
                args.bootstrap_replicates, args.bootstrap_seed + 303,
            ),
            "same_recorded_age_prediction_spread_years": paired_identity_difference(
                chip_common_subjects, full_common_subjects, "mean_same_recorded_age_prediction_spread_years",
                args.bootstrap_replicates, args.bootstrap_seed + 304,
            ),
        },
        "interpretation": "Negative values favor full-image preprocessing. This is a paired development comparison, not independent test evidence.",
    }

    gap_frequency = {
        label: {"pair_count": value["pair_count"], "identity_count": value["identity_count"]}
        for label, value in full_summary["pairwise_error_by_true_age_gap"].items()
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "subject_consistency_face_chip.csv", chip_subjects)
    write_csv(args.output_dir / "subject_consistency_full_image.csv", full_subjects)
    write_csv(args.output_dir / "image_quality_and_predictions.csv", merged)

    report = {
        "status": "AgeDB_validation_only; calibration_and_locked_test_files_not_opened",
        "source_scope": "Only the existing 3,406-row AgeDB validation prediction CSVs and listed images were read.",
        "prediction_sources": {
            "face_chip_csv_sha256": sha256_file(args.face_chip_predictions),
            "full_image_zero_margin_csv_sha256": sha256_file(args.full_image_predictions),
            "rows_matched_on_identity_and_filename": len(merged),
            "identity_count": len(identities),
        },
        "model_and_pipeline": {
            "checkpoint": "CORAL MobileNetV2 seed 43",
            "input_size": "128x128",
            "full_image_detector": "YuNet, score threshold 0.60, square crop margin 0.00",
            "face_chip_predictions": "same seed-43 checkpoint on the AgeDB supplied face chips",
        },
        "age_change_method": {
            "pair_order": "Images are ordered by recorded true age, then filename as a deterministic tie-breaker.",
            "progression_error": "absolute[(predicted age at higher recorded age - predicted age at lower recorded age) - (higher recorded age - lower recorded age)]",
            "same_recorded_age": "For pairs with equal integer age labels, use absolute predicted-age difference.",
            "age_gap_bands_years": ["0", "(0,2]", "(2,5]", ">5"],
            "aggregation": "Report pair-weighted and identity-macro summaries; confidence intervals resample identities.",
        },
        "identity_image_count_distribution": {
            "min": min(len([x for x in merged if x["subject_id"] == subject]) for subject in identities),
            "median": float(np.median([len([x for x in merged if x["subject_id"] == subject]) for subject in identities])),
            "max": max(len([x for x in merged if x["subject_id"] == subject]) for subject in identities),
            "images_per_identity_frequency": {
                str(count): sum(len([x for x in merged if x["subject_id"] == subject]) == count for subject in identities)
                for count in sorted({len([x for x in merged if x["subject_id"] == subject]) for subject in identities})
            },
        },
        "true_age_gap_pair_counts_full_image_pipeline": gap_frequency,
        "face_chip_pipeline": chip_summary,
        "full_image_pipeline": full_summary,
        "paired_pipeline_comparison_on_detected_images": paired_pipeline,
        "quality_and_condition_limits": [
            "AgeDB images are face chips rather than natural full-scene photos.",
            "Brightness, contrast, sharpness, resolution, and detector score are measured signals, not ground-truth labels for lighting, blur, pose, glasses, or occlusion.",
            "No validated natural-condition annotations are available in this AgeDB validation protocol; do not infer causal effects from the quality correlations.",
            "The identity-level validation set has already been used for model/preprocessing selection; results are development evidence, not independent generalization estimates.",
            "Identity IDs are parsed from filenames and may have residual merge/split errors documented in the split protocol.",
            "The AgeDB labels are ages at photo capture; label noise and image-date uncertainty limit interpretation of exact age progression.",
        ],
        "bootstrap": {"identity_replicates": args.bootstrap_replicates, "seed": args.bootstrap_seed},
        "pair_counts": {
            "face_chip": chip_summary["all_within_identity_pairs"]["pair_count"],
            "full_image_detected_pairs": full_summary["all_within_identity_pairs"]["pair_count"],
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output_dir / "age_consistency_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Local AgeDB age-consistency outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
