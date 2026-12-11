"""Decode age distributions from ordinal threshold probabilities."""

from __future__ import annotations

import numpy as np


def decode_ordinal_logits(
    logits: np.ndarray,
    true_ages: list[float],
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
) -> dict[str, object]:
    """Return median, expectation, quantiles, Brier score, and consistency checks."""
    scores = np.asarray(logits, dtype=np.float64)
    survival = 1.0 / (1.0 + np.exp(-np.clip(scores, -60.0, 60.0)))
    age_grid = np.arange(scores.shape[1] + 1, dtype=np.float64)
    monotonic_violations = int(np.sum(survival[:, 1:] > survival[:, :-1] + 1e-8))
    pmf = np.concatenate(
        [1.0 - survival[:, :1], survival[:, :-1] - survival[:, 1:], survival[:, -1:]],
        axis=1,
    )
    pmf = np.clip(pmf, 0.0, 1.0)
    pmf /= pmf.sum(axis=1, keepdims=True)
    cdf = np.cumsum(pmf, axis=1)
    expected = np.sum(pmf * age_grid[None, :], axis=1)
    median = np.sum(survival > 0.5, axis=1).astype(np.float64)
    lower = np.argmax(cdf >= lower_quantile, axis=1).astype(np.float64)
    upper = np.argmax(cdf >= upper_quantile, axis=1).astype(np.float64)

    true = np.asarray(true_ages, dtype=np.float64)
    threshold_targets = true[:, None] > np.arange(scores.shape[1], dtype=np.float64)[None, :]
    threshold_brier = float(np.mean(np.square(survival - threshold_targets)))
    return {
        "median_age": median,
        "expected_age": expected,
        "raw_lower_quantile": lower,
        "raw_upper_quantile": upper,
        "threshold_brier_score": threshold_brier,
        "monotonicity_violations": monotonic_violations,
        "nominal_interval_coverage": float(np.mean((true >= lower) & (true <= upper))),
        "mean_interval_width": float(np.mean(upper - lower)),
    }
