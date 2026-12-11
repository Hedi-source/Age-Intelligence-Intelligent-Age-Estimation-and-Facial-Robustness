from __future__ import annotations

import unittest

from scripts.evaluate_quality_abstention import prepare_dataset, risk_coverage


class QualityAbstentionTests(unittest.TestCase):
    def test_no_face_is_kept_as_operational_rejection(self) -> None:
        rows = prepare_dataset(
            [
                {"filename": "one.jpg", "age": "30", "median_age": "35", "status": "prediction_ready"},
                {"filename": "none.jpg", "age": "40", "median_age": "", "status": "no_face_detected"},
            ],
            "unit_test",
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum(row["detected"] for row in rows), 1)
        self.assertIsNone(rows[1]["absolute_error"])

    def test_risk_coverage_counts_no_face_and_uses_quality_ranking(self) -> None:
        source = [
            {"filename": "a.jpg", "age": "20", "median_age": "40", "status": "prediction_ready", "detector_score": "0.99"},
            {"filename": "b.jpg", "age": "20", "median_age": "20", "status": "prediction_ready", "detector_score": "0.80"},
            {"filename": "c.jpg", "age": "20", "median_age": "20", "status": "prediction_ready", "detector_score": "0.70"},
            {"filename": "d.jpg", "age": "20", "median_age": "", "status": "no_face_detected", "detector_score": ""},
        ]
        rows = prepare_dataset(source, "unit_test")
        report = risk_coverage(rows, replicates=1000, seed=7)

        self.assertEqual(report["no_face_operational_rejection_count"], 1)
        self.assertEqual(report["maximum_age_prediction_coverage_of_all_inputs"], 0.75)
        self.assertEqual(report["all_detected_baseline"]["accepted_count"], 3)
        half = report["curves"]["face_detector_score"]["curve"][3]
        self.assertEqual(half["accepted_count"], 2)
        self.assertEqual(half["coverage_of_all_inputs"], 0.5)
        self.assertAlmostEqual(half["warning_or_abstention_rate_among_detected"], 1 / 3)
        # The ranking follows the detector score, even though its highest score
        # happens to belong to the largest age error in this synthetic example.
        self.assertAlmostEqual(half["mae_years"], 10.0)
        self.assertIsNotNone(half["paired_bootstrap_ci_mae_change_vs_all_detected_years"])


if __name__ == "__main__":
    unittest.main()
