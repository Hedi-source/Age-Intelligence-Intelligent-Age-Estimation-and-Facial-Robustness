"""Distribution decoding and split-conformal calibration for age intervals."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass(frozen=True)
class IntervalCalibration:
    """Frozen split-conformal correction for a fixed raw interval procedure."""

    alpha: float
    correction_years: float
    calibration_count: int
    order_statistic_rank: int
    lower_quantile: float
    upper_quantile: float
    min_age: float
    max_age: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def ordinal_age_distribution(logits: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert CORAL logits into a probability mass function over integer ages.

    The logits encode P(age > k), for k=0,...,K-1. A valid CORAL output is
    non-increasing over k; adjacent differences then define masses over ages
    0,...,K. We fail loudly on a material monotonicity violation rather than
    silently repairing an invalid distribution.
    """
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("Expected logits with shape (n_samples, n_thresholds>=2).")
    if not np.isfinite(scores).all():
        raise ValueError("CORAL logits contain non-finite values.")

    survival = 1.0 / (1.0 + np.exp(-np.clip(scores, -60.0, 60.0)))
    violations = int(np.sum(survival[:, 1:] > survival[:, :-1] + 1e-8))
    if violations:
        raise ValueError(
            f"Found {violations} monotonicity violations; cannot form a valid age PMF."
        )

    pmf = np.concatenate(
        [
            1.0 - survival[:, :1],
            survival[:, :-1] - survival[:, 1:],
            survival[:, -1:],
        ],
        axis=1,
    )
    pmf = np.clip(pmf, 0.0, 1.0)
    row_sums = pmf.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or not np.isfinite(row_sums).all():
        raise ValueError("CORAL output did not produce a normalizable age distribution.")
    pmf /= row_sums
    return pmf, violations


def raw_equal_tailed_intervals(
    logits: np.ndarray,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return mean, median, and discrete equal-tailed raw age intervals."""
    if not 0.0 < lower_quantile < upper_quantile < 1.0:
        raise ValueError("Quantiles must satisfy 0 < lower < upper < 1.")
    pmf, _ = ordinal_age_distribution(logits)
    scores = np.asarray(logits, dtype=np.float64)
    survival = 1.0 / (1.0 + np.exp(-np.clip(scores, -60.0, 60.0)))
    age_grid = np.arange(pmf.shape[1], dtype=np.float64)
    cdf = np.cumsum(pmf, axis=1)
    lower = np.argmax(cdf >= lower_quantile, axis=1).astype(np.float64)
    upper = np.argmax(cdf >= upper_quantile, axis=1).astype(np.float64)
    expected = np.sum(pmf * age_grid[None, :], axis=1)
    # Match the project's established CORAL median decode exactly.
    median = np.sum(survival > 0.5, axis=1).astype(np.float64)
    return expected, median, lower, upper


def fit_split_conformal_correction(
    true_ages: np.ndarray,
    raw_lower: np.ndarray,
    raw_upper: np.ndarray,
    alpha: float = 0.10,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    min_age: float = 0.0,
    max_age: float = 120.0,
) -> IntervalCalibration:
    """Fit the signed CQR-style correction on one score per calibration unit."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    if not (
        np.isclose(lower_quantile, alpha / 2.0)
        and np.isclose(upper_quantile, 1.0 - alpha / 2.0)
    ):
        raise ValueError("Raw interval quantiles must be equal-tailed for the target alpha.")
    y = np.asarray(true_ages, dtype=np.float64).reshape(-1)
    lower = np.asarray(raw_lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(raw_upper, dtype=np.float64).reshape(-1)
    if not (len(y) == len(lower) == len(upper)) or not len(y):
        raise ValueError("Calibration ages and interval bounds must be non-empty and aligned.")
    if not (np.isfinite(y).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("Calibration values contain non-finite numbers.")
    if np.any(lower > upper):
        raise ValueError("Raw interval has an inverted lower and upper bound.")
    if np.any((y < min_age) | (y > max_age)):
        raise ValueError(f"Calibration ages must lie in [{min_age}, {max_age}].")

    # Signed interval nonconformity: negative scores permit principled
    # contraction when the raw intervals are over-wide; positive scores widen.
    scores = np.maximum(lower - y, y - upper)
    n = len(scores)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        correction = math.inf
    else:
        correction = float(np.sort(scores, kind="mergesort")[rank - 1])
    return IntervalCalibration(
        alpha=alpha,
        correction_years=correction,
        calibration_count=n,
        order_statistic_rank=rank,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        min_age=min_age,
        max_age=max_age,
    )


def apply_conformal_correction(
    raw_lower: np.ndarray,
    raw_upper: np.ndarray,
    correction_years: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply the signed correction and handle empty contractions.

    If a negative correction would invert an interval, the conformalized set
    is empty. In that case we return the original raw interval and count the
    fallback. Returning the raw interval is an explicitly documented
    superset safeguard for this particular negative-correction edge case.
    """
    lower = np.asarray(raw_lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(raw_upper, dtype=np.float64).reshape(-1)
    if len(lower) != len(upper) or not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Raw interval bounds must be finite and have equal length.")
    if np.any(lower > upper):
        raise ValueError("Raw interval has an inverted lower and upper bound.")

    if not np.isfinite(correction_years):
        raise ValueError("Calibration correction is infinite; more calibration units are required.")
    adjusted_lower = lower - correction_years
    adjusted_upper = upper + correction_years
    inverted = adjusted_lower > adjusted_upper
    fallback_count = int(np.sum(inverted))
    adjusted_lower[inverted] = lower[inverted]
    adjusted_upper[inverted] = upper[inverted]

    return adjusted_lower, adjusted_upper, fallback_count


def apply_interval_calibration(
    raw_lower: np.ndarray,
    raw_upper: np.ndarray,
    calibration: IntervalCalibration,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Apply conformal correction and intersect with the declared age domain.

    For any true age inside [min_age, max_age], this intersection leaves the
    coverage indicator unchanged. Preserve an empty intersection as empty;
    do not replace it with a boundary point or expand it. Empty intervals are
    encoded by lower > upper and handled explicitly by interval_metrics.
    """
    adjusted_lower, adjusted_upper, fallback_count = apply_conformal_correction(
        raw_lower, raw_upper, calibration.correction_years
    )

    # For outcomes inside the declared domain, membership is identical before
    # and after intersecting the conformal interval with that domain.
    adjusted_lower = np.maximum(adjusted_lower, calibration.min_age)
    adjusted_upper = np.minimum(adjusted_upper, calibration.max_age)
    empty_count = int(np.sum(adjusted_lower > adjusted_upper))
    return adjusted_lower, adjusted_upper, fallback_count, empty_count


def interval_metrics(
    true_ages: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    include_wilson_ci: bool = True,
) -> dict[str, float | int | None]:
    """Summarize coverage and width; optionally report a Wilson interval.

    Wilson bounds are appropriate for a fixed evaluation procedure on
    independent evaluation units. They should be omitted for the calibration
    sample itself because its intervals were fitted using those observations.
    """
    y = np.asarray(true_ages, dtype=np.float64).reshape(-1)
    lo = np.asarray(lower, dtype=np.float64).reshape(-1)
    hi = np.asarray(upper, dtype=np.float64).reshape(-1)
    if not (len(y) == len(lo) == len(hi)) or not len(y):
        raise ValueError("Ages and interval bounds must be non-empty and aligned.")
    if not (np.isfinite(y).all() and np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("Ages and interval bounds must be finite.")
    empty = lo > hi
    covered = (~empty) & (y >= lo) & (y <= hi)
    # Empty sets have zero width. Conditional widths are also reported so
    # empty predictions cannot make the mean width look deceptively useful.
    widths = np.maximum(hi - lo, 0.0)
    nonempty_widths = widths[~empty]
    successes = int(np.sum(covered))
    n = len(y)
    p = successes / n
    metrics: dict[str, float | int | None] = {
        "count": n,
        "covered_count": successes,
        "coverage": float(p),
        "empty_interval_count": int(np.sum(empty)),
        "nonempty_interval_count": int(np.sum(~empty)),
        "nonempty_rate": float(np.mean(~empty)),
        "mean_width_years": float(np.mean(widths)),
        "median_width_years": float(np.median(widths)),
        "p90_width_years": float(np.quantile(widths, 0.90)),
        "mean_width_nonempty_years": (
            float(np.mean(nonempty_widths)) if len(nonempty_widths) else None
        ),
        "median_width_nonempty_years": (
            float(np.median(nonempty_widths)) if len(nonempty_widths) else None
        ),
        "p90_width_nonempty_years": (
            float(np.quantile(nonempty_widths, 0.90)) if len(nonempty_widths) else None
        ),
    }
    if include_wilson_ci:
        z = 1.959963984540054
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
        metrics["coverage_wilson_95pct_lower"] = float(max(0.0, center - half))
        metrics["coverage_wilson_95pct_upper"] = float(min(1.0, center + half))
    return metrics
