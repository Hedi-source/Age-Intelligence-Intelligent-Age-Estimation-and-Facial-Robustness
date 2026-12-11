"""Metrics and age-band conversion for scalar age predictions."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


AGE_BANDS = (
    (0, 12, "0-12"),
    (13, 19, "13-19"),
    (20, 39, "20-39"),
    (40, 59, "40-59"),
    (60, 120, "60+"),
)


def age_band(age: float) -> str:
    for lower, upper, name in AGE_BANDS:
        if lower <= age <= upper:
            return name
    return "out_of_range"


def classification_metrics(
    true_labels: list[str], predicted_labels: list[str]
) -> dict[str, float]:
    labels = [name for _, _, name in AGE_BANDS]
    per_class: list[dict[str, float]] = []
    correct = 0
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(true_labels, predicted_labels))
        fp = sum(t != label and p == label for t, p in zip(true_labels, predicted_labels))
        fn = sum(t == label and p != label for t, p in zip(true_labels, predicted_labels))
        support = sum(t == label for t in true_labels)
        correct += tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"precision": precision, "recall": recall, "f1": f1, "support": support})
    n = len(true_labels)
    return {
        "accuracy": correct / n if n else 0.0,
        "macro_precision": float(np.mean([row["precision"] for row in per_class])),
        "macro_recall": float(np.mean([row["recall"] for row in per_class])),
        "macro_f1": float(np.mean([row["f1"] for row in per_class])),
    }


def regression_report(
    true_ages: list[float],
    predicted_ages: list[float],
    subject_ids: list[str] | None = None,
) -> dict[str, object]:
    true = np.asarray(true_ages, dtype=np.float64)
    predicted = np.clip(np.asarray(predicted_ages, dtype=np.float64), 0.0, 120.0)
    absolute_errors = np.abs(predicted - true)
    bands: dict[str, dict[str, float | int | None]] = {}
    for lower, upper, name in AGE_BANDS:
        mask = (true >= lower) & (true <= upper)
        bands[name] = {
            "count": int(mask.sum()),
            "mae": float(absolute_errors[mask].mean()) if mask.any() else None,
        }
    report: dict[str, object] = {
        "count": int(len(true)),
        "mae": float(absolute_errors.mean()) if len(true) else None,
        "median_absolute_error": float(np.median(absolute_errors)) if len(true) else None,
        "rmse": float(np.sqrt(np.mean(np.square(predicted - true)))) if len(true) else None,
        "age_band_mae": bands,
        "age_group": classification_metrics(
            [age_band(age) for age in true], [age_band(age) for age in predicted]
        ),
    }
    if subject_ids is not None:
        per_subject: dict[str, list[float]] = defaultdict(list)
        for subject, error in zip(subject_ids, absolute_errors):
            per_subject[subject].append(float(error))
        report["subject_count"] = len(per_subject)
        report["subject_macro_mae"] = float(
            np.mean([np.mean(errors) for errors in per_subject.values()])
        )
    return report
