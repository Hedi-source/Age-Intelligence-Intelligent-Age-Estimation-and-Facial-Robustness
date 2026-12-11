from __future__ import annotations

import unittest

from scripts.evaluate_agedb_age_consistency import pair_rows, paired_identity_difference


class AgeConsistencyTests(unittest.TestCase):
    def test_progression_error_subtracts_real_age_change(self) -> None:
        images = [
            {"subject_id": "person", "filename": "a.jpg", "true_age": 20.0, "chip_median_age": 25.0,
             "luminance_mean": 100.0, "sharpness_laplacian_var": 10.0, "detector_score": 0.9},
            {"subject_id": "person", "filename": "b.jpg", "true_age": 30.0, "chip_median_age": 35.0,
             "luminance_mean": 120.0, "sharpness_laplacian_var": 20.0, "detector_score": 0.8},
        ]
        pair = pair_rows(images, "chip_median_age")[0]
        self.assertEqual(pair["true_age_gap_years"], 10.0)
        self.assertEqual(pair["predicted_age_gap_years"], 10.0)
        self.assertEqual(pair["progression_error_years"], 0.0)

    def test_equal_age_pair_measures_prediction_spread(self) -> None:
        images = [
            {"subject_id": "person", "filename": "a.jpg", "true_age": 35.0, "chip_median_age": 30.0,
             "luminance_mean": 100.0, "sharpness_laplacian_var": 10.0, "detector_score": 0.9},
            {"subject_id": "person", "filename": "b.jpg", "true_age": 35.0, "chip_median_age": 42.0,
             "luminance_mean": 120.0, "sharpness_laplacian_var": 20.0, "detector_score": 0.8},
        ]
        pair = pair_rows(images, "chip_median_age")[0]
        self.assertEqual(pair["age_gap_band"], "same_recorded_age")
        self.assertEqual(pair["progression_error_years"], 12.0)

    def test_pipeline_difference_pairs_the_same_identities(self) -> None:
        left = [
            {"subject_id": "a", "within_identity_mae_years": 10.0},
            {"subject_id": "b", "within_identity_mae_years": 20.0},
        ]
        right = [
            {"subject_id": "a", "within_identity_mae_years": 8.0},
            {"subject_id": "b", "within_identity_mae_years": 24.0},
            {"subject_id": "unmatched", "within_identity_mae_years": 0.0},
        ]
        result = paired_identity_difference(left, right, "within_identity_mae_years", 1000, 9)
        self.assertEqual(result["identity_count"], 2)
        self.assertEqual(result["mean_full_image_minus_face_chip"], 1.0)


if __name__ == "__main__":
    unittest.main()
