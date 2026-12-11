"""Compare two full-image AgeDB validation runs with identity-level bootstrap."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

AGE_DB_VALIDATION_IMAGE_COUNT = 3406
AGE_DB_VALIDATION_IDENTITY_COUNT = 115
PRIMARY_DECODER = "expected_age"
MIN_IDENTITY_MACRO_MAE_GAIN_YEARS = 0.25
MAX_IMAGE_MAE_REGRESSION_YEARS = 0.25
MAX_SUPPORTED_BAND_MAE_REGRESSION_YEARS = 1.0
MIN_BAND_IMAGES_FOR_GUARD = 50
MIN_BAND_IDENTITIES_FOR_GUARD = 30
AGE_GROUPS = ("0-12", "13-19", "20-39", "40-59", "60+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"filename", "subject_id", "age", "status", "expected_age", "median_age", "age_group"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} lacks required columns: {sorted(required)}")
    indexed = {row["filename"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate filenames in {path}")
    return indexed


def compare_runs(
    reference: dict[str, dict[str, str]],
    candidate: dict[str, dict[str, str]],
    bootstrap_replicates: int = 5000,
    seed: int = 2026,
) -> dict[str, object]:
    """Apply the existing clean-image rule to two fixed validation tables."""
    if bootstrap_replicates < 100 or seed < 0:
        raise ValueError("Use at least 100 bootstrap replicates and a nonnegative seed.")
    if len(reference) != AGE_DB_VALIDATION_IMAGE_COUNT:
        raise ValueError("Input count does not match the fixed AgeDB validation image count.")
    identity_count = len({row["subject_id"] for row in reference.values()})
    if identity_count != AGE_DB_VALIDATION_IDENTITY_COUNT:
        raise ValueError("Input identities do not match the fixed AgeDB validation identity count.")
    if reference.keys() != candidate.keys():
        raise ValueError("Reference and candidate must contain exactly the same filenames.")
    for filename in reference:
        a, b = reference[filename], candidate[filename]
        if a["subject_id"] != b["subject_id"] or float(a["age"]) != float(b["age"]):
            raise ValueError(f"Identity or age mismatch for {filename}")

    bands = ((0, 12, "0-12"), (13, 19, "13-19"), (20, 39, "20-39"),
             (40, 59, "40-59"), (60, 120, "60+"))
    for filename in reference:
        if reference[filename]["status"] != candidate[filename]["status"]:
            raise ValueError("Detection status differs for identical images/settings; inspect preprocessing.")
    rng = np.random.default_rng(seed)
    bootstrap_draws = rng.integers(
        0, AGE_DB_VALIDATION_IDENTITY_COUNT,
        size=(bootstrap_replicates, AGE_DB_VALIDATION_IDENTITY_COUNT),
    )
    decoded: dict[str, object] = {}
    for decoder in ("expected_age", "median_age"):
        matched = []
        only_reference = only_candidate = 0
        for filename in reference:
            a, b = reference[filename], candidate[filename]
            ok_a, ok_b = a["status"] == "prediction_ready", b["status"] == "prediction_ready"
            only_reference += int(ok_a and not ok_b)
            only_candidate += int(ok_b and not ok_a)
            if ok_a and ok_b:
                matched.append((a, b))
        if not matched:
            raise RuntimeError("No common successful detections.")
        per_subject: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        per_band: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for a, b in matched:
            age = float(a["age"])
            err_a = abs(float(a[decoder]) - age)
            err_b = abs(float(b[decoder]) - age)
            per_subject[a["subject_id"]].append((err_a, err_b, age))
            label = next(label for lower, upper, label in bands if lower <= age <= upper)
            per_band[label].append((err_a, err_b))
        ids = sorted(per_subject)
        ref_identity_maes = np.asarray([np.mean([x[0] for x in per_subject[s]]) for s in ids])
        cand_identity_maes = np.asarray([np.mean([x[1] for x in per_subject[s]]) for s in ids])
        deltas = cand_identity_maes - ref_identity_maes
        if len(ids) != AGE_DB_VALIDATION_IDENTITY_COUNT:
            raise ValueError("Expected all 115 validation identities to have paired detections.")
        boot = deltas[bootstrap_draws].mean(axis=1)
        ci = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
        image_delta = float(
            np.mean([x[1] for vals in per_subject.values() for x in vals])
            - np.mean([x[0] for vals in per_subject.values() for x in vals])
        )
        band_metrics = {}
        for label, values in per_band.items():
            identity_count = len({a["subject_id"] for a, b in matched
                                  if next(name for lo, hi, name in bands if lo <= float(a["age"]) <= hi) == label})
            band_metrics[label] = {
                "count": len(values),
                "identity_count": identity_count,
                "reference_mae": float(np.mean([x[0] for x in values])),
                "candidate_mae": float(np.mean([x[1] for x in values])),
                "candidate_minus_reference_mae": float(np.mean([x[1] - x[0] for x in values])),
            }
        group_true, reference_group_pred, candidate_group_pred = [], [], []
        for a, b in matched:
            label = next(name for lo, hi, name in bands if lo <= float(a["age"]) <= hi)
            group_true.append(label)
            reference_group_pred.append(a["age_group"])
            candidate_group_pred.append(b["age_group"])

        def macro_f1(predicted: list[str]) -> float:
            f1_values = []
            for label in AGE_GROUPS:
                tp = sum(t == label and p == label for t, p in zip(group_true, predicted))
                fp = sum(t != label and p == label for t, p in zip(group_true, predicted))
                fn = sum(t == label and p != label for t, p in zip(group_true, predicted))
                denom = 2 * tp + fp + fn
                f1_values.append(2 * tp / denom if denom else 0.0)
            return float(np.mean(f1_values))
        result = {
            "matched_images": len(matched),
            "matched_identities": len(ids),
            "reference_image_mae": float(np.mean([x[0] for vals in per_subject.values() for x in vals])),
            "candidate_image_mae": float(np.mean([x[1] for vals in per_subject.values() for x in vals])),
            "reference_identity_macro_mae": float(ref_identity_maes.mean()),
            "candidate_identity_macro_mae": float(cand_identity_maes.mean()),
            "candidate_minus_reference_identity_macro_mae": float(deltas.mean()),
            "paired_identity_bootstrap_95pct_ci_years": ci,
            "candidate_minus_reference_image_mae_years": image_delta,
            "reference_age_group_macro_f1": macro_f1(reference_group_pred),
            "candidate_age_group_macro_f1": macro_f1(candidate_group_pred),
            "candidate_minus_reference_age_group_macro_f1": (
                macro_f1(candidate_group_pred) - macro_f1(reference_group_pred)
            ),
            "reference_only_detections": only_reference,
            "candidate_only_detections": only_candidate,
            "mae_by_true_age_band": band_metrics,
        }
        decoded[decoder] = result

    primary = decoded[PRIMARY_DECODER]
    lower_ci, upper_ci = primary["paired_identity_bootstrap_95pct_ci_years"]
    supported_band_regressions = [
        metrics["candidate_minus_reference_mae"]
        for metrics in primary["mae_by_true_age_band"].values()
        if metrics["count"] >= MIN_BAND_IMAGES_FOR_GUARD
        and metrics["identity_count"] >= MIN_BAND_IDENTITIES_FOR_GUARD
    ]
    checks = {
        "identity_macro_gain_at_least_0p25_years_and_ci_below_zero": (
            primary["candidate_minus_reference_identity_macro_mae"]
            <= -MIN_IDENTITY_MACRO_MAE_GAIN_YEARS and upper_ci < 0.0
        ),
        "image_mae_regression_at_most_0p25_years": (
            primary["candidate_minus_reference_image_mae_years"]
            <= MAX_IMAGE_MAE_REGRESSION_YEARS
        ),
        "supported_age_band_regressions_at_most_1_year": all(
            delta <= MAX_SUPPORTED_BAND_MAE_REGRESSION_YEARS
            for delta in supported_band_regressions
        ),
        "face_detection_status_identical": True,
    }

    output = {
        "scope": "AgeDB validation only; candidate and reference full-image predictions paired by filename",
        "bootstrap_unit": "identity; all images for a sampled identity stay together",
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "decoders": decoded,
        "predeclared_primary_decoder": PRIMARY_DECODER,
        "predeclared_acceptance_rule": {
            "identity_macro_mae_gain_minimum_years": MIN_IDENTITY_MACRO_MAE_GAIN_YEARS,
            "identity_bootstrap_95pct_ci_upper_must_be_below_years": 0.0,
            "maximum_image_mae_regression_years": MAX_IMAGE_MAE_REGRESSION_YEARS,
            "maximum_supported_age_band_mae_regression_years": MAX_SUPPORTED_BAND_MAE_REGRESSION_YEARS,
            "age_band_guard_minimum_images": MIN_BAND_IMAGES_FOR_GUARD,
            "age_band_guard_minimum_identities": MIN_BAND_IDENTITIES_FOR_GUARD,
            "detection_status_must_match_for_every_image": True,
            "secondary_only": ["median_age decoder", "age-group macro-F1"],
        },
        "acceptance_checks": checks,
        "candidate_decision": "accept_for_final_calibration" if all(checks.values()) else "reject_keep_seed_43",
        "note": "Development model-selection comparison; not an independent final-test estimate.",
    }
    return output


def main() -> None:
    args = parse_args()
    output = compare_runs(
        read_rows(args.reference), read_rows(args.candidate),
        args.bootstrap_replicates, args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(output, indent=2, allow_nan=False))
    print(f"Wrote comparison: {args.output.resolve()}")


if __name__ == "__main__":
    main()
