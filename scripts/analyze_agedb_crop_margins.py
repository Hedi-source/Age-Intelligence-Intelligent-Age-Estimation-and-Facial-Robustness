"""Summarize saved AgeDB validation crop-margin predictions only."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-predictions", type=Path,
        default=PROJECT_ROOT / "artifacts" / "seed_comparison" / "coral_seed_43" / "agedb_validation_predictions.csv",
    )
    parser.add_argument(
        "--prediction-dir", type=Path,
        default=PROJECT_ROOT / "artifacts" / "crop_margin_validation",
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "artifacts" / "crop_margin_validation" / "paired_analysis.json",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_baseline(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_csv(path)
    required = {"filename", "subject_id", "true_age", "median_age", "expected_age"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Validation-only predictions need columns: {sorted(required)}")
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        filename = row["filename"]
        if filename in indexed:
            raise ValueError(f"Duplicate validation filename: {filename}")
        indexed[filename] = {
            "subject_id": row["subject_id"],
            "age": float(row["true_age"]),
            "median_age": float(row["median_age"]),
            "expected_age": float(row["expected_age"]),
        }
    if len(indexed) != 3406 or len({r["subject_id"] for r in indexed.values()}) != 115:
        raise ValueError("Validation-only baseline does not match the frozen 3,406/115 split.")
    return indexed


def subject_bootstrap_ci(values: np.ndarray, replicates: int, seed: int) -> list[float]:
    if values.ndim != 1 or not len(values):
        raise ValueError("Need one paired difference per subject for cluster bootstrap.")
    if replicates < 1000:
        raise ValueError("Use at least 1,000 bootstrap replicates.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    bootstrap_means = np.mean(values[indices], axis=1)
    return [float(value) for value in np.quantile(bootstrap_means, [0.025, 0.975])]


def paired_decode_analysis(
    baseline: dict[str, dict[str, Any]],
    current: dict[str, dict[str, str]],
    decode: str,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    from age_intelligence.evaluation.age_metrics import regression_report

    subject_errors: dict[str, list[float]] = defaultdict(list)
    base_ages: list[float] = []
    base_preds: list[float] = []
    current_preds: list[float] = []
    subjects: list[str] = []
    true_ages: list[float] = []
    for filename, row in current.items():
        if row["status"] != "prediction_ready":
            continue
        if filename not in baseline:
            raise ValueError(f"Current prediction absent from validation baseline: {filename}")
        old = baseline[filename]
        subject = row["subject_id"]
        age = float(row["age"])
        if subject != old["subject_id"] or not np.isclose(age, old["age"], atol=1e-9):
            raise ValueError(f"Validation label or identity mismatch for {filename}")
        new_prediction = float(row[decode])
        old_prediction = float(old[decode])
        subject_errors[subject].append(
            abs(new_prediction - age) - abs(old_prediction - age)
        )
        base_ages.append(age)
        base_preds.append(old_prediction)
        current_preds.append(new_prediction)
        subjects.append(subject)
        true_ages.append(age)

    subject_differences = np.asarray(
        [np.mean(errors) for _, errors in sorted(subject_errors.items())],
        dtype=np.float64,
    )
    return {
        "matched_image_count": len(true_ages),
        "matched_subject_count": len(subject_differences),
        "direct_face_chip_metrics_on_same_images": regression_report(
            base_ages, base_preds, subjects
        ),
        "detector_crop_metrics_on_same_images": regression_report(
            true_ages, current_preds, subjects
        ),
        "subject_macro_mae_difference_years_detector_minus_direct": float(
            subject_differences.mean()
        ),
        "subject_cluster_bootstrap_95pct_ci_years": subject_bootstrap_ci(
            subject_differences, bootstrap_replicates, bootstrap_seed
        ),
        "bootstrap_unit": "identity; all image differences for sampled identities stay together",
    }


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates < 1000:
        raise ValueError("Use at least 1,000 bootstrap replicates.")
    baseline = load_baseline(args.validation_predictions)
    margins = [0.0, 0.15, 0.30]
    from age_intelligence.evaluation.age_metrics import age_band, classification_metrics

    reports: list[dict[str, Any]] = []
    common_success_sets: list[set[str]] = []
    for margin in margins:
        tag = f"{margin:.3f}".replace(".", "p")
        path = args.prediction_dir / f"predictions_margin_{tag}.csv"
        rows = read_csv(path)
        required = {
            "filename", "subject_id", "age", "status",
            "crop_margin_ratio", "detector_score", "median_age", "expected_age", "age_group",
        }
        if not rows or not required.issubset(rows[0]):
            raise ValueError(f"Margin predictions missing columns: {sorted(required)}")
        indexed = {row["filename"]: row for row in rows}
        if len(indexed) != 3406 or set(indexed) != set(baseline):
            raise ValueError(f"Margin {margin} does not match the 3,406 validation filenames.")
        successes = {name for name, row in indexed.items() if row["status"] == "prediction_ready"}
        common_success_sets.append(successes)

        age_bands: list[dict[str, Any]] = []
        for low, high, label in ((0, 12, "0-12"), (13, 19, "13-19"), (20, 39, "20-39"), (40, 59, "40-59"), (60, 120, "60+")):
            selected = [r for r in rows if low <= float(r["age"]) <= high]
            detected = [r for r in selected if r["status"] == "prediction_ready"]
            age_bands.append({
                "age_group": label,
                "image_count": len(selected),
                "detected_count": len(detected),
                "no_face_count": len(selected) - len(detected),
                "detection_rate": len(detected) / len(selected) if selected else None,
            })

        detected_rows = [indexed[name] for name in sorted(successes)]
        reports.append({
            "margin": margin,
            "all_image_count": len(rows),
            "detected_count": len(successes),
            "detection_rate": len(successes) / len(rows),
            "no_face_count": len(rows) - len(successes),
            "detection_by_true_age_group": age_bands,
            "age_group_from_pmf": classification_metrics(
                [age_band(float(r["age"])) for r in detected_rows],
                [r["age_group"] for r in detected_rows],
            ),
            "paired_median_decode": paired_decode_analysis(
                baseline, indexed, "median_age", args.bootstrap_replicates,
                args.bootstrap_seed + int(margin * 1000),
            ),
            "paired_expected_age_decode": paired_decode_analysis(
                baseline, indexed, "expected_age", args.bootstrap_replicates,
                args.bootstrap_seed + 10000 + int(margin * 1000),
            ),
            "prediction_file_sha256": sha256(path),
        })

    if any(successes != common_success_sets[0] for successes in common_success_sets[1:]):
        raise ValueError("Crop margin changed detector success set; paired comparison is not aligned.")

    report = {
        "status": "development_validation_only; this_analysis_uses_validation_only_files",
        "validation_predictions_sha256": sha256(args.validation_predictions),
        "image_count": 3406,
        "subject_count": 115,
        "margins": reports,
        "interpretation": [
            "Paired bootstrap resamples identities, not individual images, preserving within-person dependence.",
            "A negative subject-macro MAE difference favors the detector crop on this matched validation set.",
            "These development-set confidence intervals do not estimate final-test performance because AgeDB validation was already used for model selection.",
            "All ages and predictions in this report belong only to the validation split; no calibration or locked-test files are read.",
        ],
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Local paired analysis: {args.output.resolve()}")


if __name__ == "__main__":
    main()
