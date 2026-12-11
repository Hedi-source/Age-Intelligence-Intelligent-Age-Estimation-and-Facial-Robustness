from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from age_intelligence.evaluation.interval_calibration import (  # noqa: E402
    IntervalCalibration,
    apply_conformal_correction,
    apply_interval_calibration,
    fit_split_conformal_correction,
    interval_metrics,
)


class IntervalSupportTests(unittest.TestCase):
    def make_calibration(self, correction: float) -> IntervalCalibration:
        return IntervalCalibration(
            alpha=0.10,
            correction_years=correction,
            calibration_count=90,
            order_statistic_rank=82,
            lower_quantile=0.05,
            upper_quantile=0.95,
            min_age=0.0,
            max_age=120.0,
        )

    def test_intersection_clips_both_endpoints_without_changing_correction(self) -> None:
        raw_lower = np.array([118.0])
        raw_upper = np.array([120.0])
        before_lower, before_upper, _ = apply_conformal_correction(
            raw_lower, raw_upper, correction_years=3.0
        )
        lower, upper, fallback, empty = apply_interval_calibration(
            raw_lower, raw_upper, self.make_calibration(3.0)
        )

        np.testing.assert_array_equal(before_lower, [115.0])
        np.testing.assert_array_equal(before_upper, [123.0])
        np.testing.assert_array_equal(lower, [115.0])
        np.testing.assert_array_equal(upper, [120.0])
        self.assertEqual(fallback, 0)
        self.assertEqual(empty, 0)
        self.assertEqual(interval_metrics([120.0], lower, upper)["coverage"], 1.0)

    def test_empty_support_intersection_is_preserved_and_counted(self) -> None:
        lower, upper, fallback, empty = apply_interval_calibration(
            np.array([124.0]), np.array([130.0]), self.make_calibration(3.0)
        )
        self.assertGreater(lower[0], upper[0])
        self.assertEqual(fallback, 0)
        self.assertEqual(empty, 1)

        metrics = interval_metrics([120.0], lower, upper, include_wilson_ci=False)
        self.assertEqual(metrics["coverage"], 0.0)
        self.assertEqual(metrics["empty_interval_count"], 1)
        self.assertEqual(metrics["nonempty_rate"], 0.0)
        self.assertEqual(metrics["mean_width_years"], 0.0)
        self.assertIsNone(metrics["mean_width_nonempty_years"])

    def test_negative_correction_crossing_falls_back_to_raw_interval(self) -> None:
        lower, upper, fallback, empty = apply_interval_calibration(
            np.array([0.0]), np.array([3.0]), self.make_calibration(-2.0)
        )
        np.testing.assert_array_equal(lower, [0.0])
        np.testing.assert_array_equal(upper, [3.0])
        self.assertEqual(fallback, 1)
        self.assertEqual(empty, 0)

    def test_calibration_labels_outside_declared_domain_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_split_conformal_correction(
                true_ages=np.array([121.0]),
                raw_lower=np.array([100.0]),
                raw_upper=np.array([120.0]),
                min_age=0.0,
                max_age=120.0,
            )


if __name__ == "__main__":
    unittest.main()
