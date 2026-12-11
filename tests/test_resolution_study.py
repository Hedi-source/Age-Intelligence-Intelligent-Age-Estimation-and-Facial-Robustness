"""Regression checks for study decisions, isolation, determinism, and caches."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.compare_full_image_age_models import compare_runs
from scripts.resolution_study_support import (
    EpochSelection, ExecutionBudget, PROTOCOL, clean_criteria_pass, corruption_guard, validate_table,
)
from scripts.evaluate_agedb_robustness import CONDITIONS


def table(error: float) -> dict:
    return {
        f"{i}.jpg": {"filename": f"{i}.jpg", "subject_id": f"subject{i % 115:03d}",
                     "age": 40.0, "status": "prediction_ready", "expected_age": 40.0 + error,
                     "median_age": 40.0 + error, "age_group": "40-59"}
        for i in range(3406)
    }


def corrupted(error: float) -> dict:
    rows = list(table(error).values())[:115]
    return {condition: copy.deepcopy(rows) for condition in CONDITIONS[1:]}


class DecisionTests(unittest.TestCase):
    def test_epoch_zero_survives_worse_training_and_ties(self):
        selector = EpochSelection()
        self.assertEqual(selector.update(0, 10.0), (True, False))
        self.assertEqual(selector.update(1, 10.0), (False, True))
        self.assertEqual(selector.best_epoch, 0)
        with self.assertRaises(ValueError):
            selector.update(2, float("nan"))

    def test_supported_age_band_guard_can_reject_an_overall_gain(self):
        reference, candidate = table(4), table(3)
        for i in range(100):
            name = f"{i}.jpg"
            reference[name].update(age=20.0, expected_age=24.0, median_age=24.0)
            candidate[name].update(age=20.0, expected_age=26.0, median_age=26.0)
        result = compare_runs(reference, candidate, 100, 2026)
        self.assertTrue(result["acceptance_checks"]["identity_macro_gain_at_least_0p25_years_and_ci_below_zero"])
        self.assertFalse(result["acceptance_checks"]["supported_age_band_regressions_at_most_1_year"])

    def test_expected_age_beats_both_references(self):
        candidate = table(3)
        original = compare_runs(table(4), candidate, 100, 2026)
        control = compare_runs(table(3.5), candidate, 100, 2026)
        self.assertTrue(clean_criteria_pass(original, control))

    def test_no_change_and_insufficient_control_gain_are_rejected(self):
        unchanged = compare_runs(table(4), table(4), 100, 2026)
        self.assertFalse(clean_criteria_pass(unchanged, unchanged))
        original = compare_runs(table(4), table(3), 100, 2026)
        control = compare_runs(table(3.1), table(3), 100, 2026)
        self.assertFalse(clean_criteria_pass(original, control))

    def test_minimum_gain_boundary_and_seed_are_fixed(self):
        result = compare_runs(table(4), table(3.75), 100, 2026)
        self.assertTrue(result["acceptance_checks"]["identity_macro_gain_at_least_0p25_years_and_ci_below_zero"])
        self.assertEqual(PROTOCOL["bootstrap_seed"], 2026)
        self.assertEqual(PROTOCOL["minimum_gain_years"], 0.25)

    def test_missing_identity_changed_label_or_detection_fails(self):
        reference, candidate = table(4), table(3)
        candidate.pop("0.jpg")
        with self.assertRaises(ValueError):
            validate_table(reference, candidate)
        candidate = table(3)
        candidate["0.jpg"]["age"] = 41
        with self.assertRaises(ValueError):
            validate_table(reference, candidate)
        candidate = table(3)
        candidate["0.jpg"]["status"] = "no_face_detected"
        with self.assertRaises(ValueError):
            validate_table(reference, candidate)

    def test_nonfinite_predictions_fail(self):
        candidate = table(3)
        candidate["0.jpg"]["expected_age"] = float("nan")
        with self.assertRaises(ValueError):
            validate_table(table(4), candidate)

    def test_corruption_average_and_individual_guards(self):
        self.assertTrue(corruption_guard(corrupted(4), corrupted(4.5))["passed"])
        self.assertFalse(corruption_guard(corrupted(4), corrupted(5.1))["passed"])
        candidate = corrupted(4)
        for row in candidate[CONDITIONS[1]]:
            row["expected_age"] = 47
        self.assertFalse(corruption_guard(corrupted(4), candidate)["passed"])

    def test_missing_condition_or_duplicate_corruption_row_fails(self):
        candidate = corrupted(4)
        candidate.pop(CONDITIONS[1])
        with self.assertRaises(ValueError):
            corruption_guard(corrupted(4), candidate)
        candidate = corrupted(4)
        candidate[CONDITIONS[1]].append(candidate[CONDITIONS[1]][0])
        with self.assertRaises(ValueError):
            corruption_guard(corrupted(4), candidate)

    def test_budget_tracks_only_active_time_and_blocks_interrupted_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with ExecutionBudget(root) as budget:
                budget.check()
            data = json.loads((root / "execution_budget.json").read_text())
            self.assertFalse(data["active"])
            data["active"] = True
            (root / "execution_budget.json").write_text(json.dumps(data))
            with self.assertRaises(RuntimeError):
                ExecutionBudget(root)


@unittest.skipUnless(importlib.util.find_spec('tensorflow'),
                     'Optional CORAL research environment requires TensorFlow')
class DatasetTests(unittest.TestCase):
    def test_training_randomness_and_validation_resize(self):
        import tensorflow as tf
        from PIL import Image
        from scripts.run_resolution_study import training_dataset, validation_dataset

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = np.random.default_rng(1).integers(0, 256, (200, 200, 3), dtype=np.uint8)
            Image.fromarray(image).save(root / "one.jpg")
            Image.fromarray(image).save(root / "crop.png")
            manifest = root / "train.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["filename", "age"])
                writer.writeheader()
                writer.writerow({"filename": "one.jpg", "age": 40})
            epoch = tf.Variable(0, trainable=False, dtype=tf.int32)
            with patch("scripts.run_resolution_study.fixed_paths", return_value={"training_manifest": manifest}):
                tf.keras.utils.set_random_seed(43)
                first = next(iter(training_dataset(root, 128, epoch, tf)))[0].numpy()
                tf.keras.utils.set_random_seed(43)
                second = next(iter(training_dataset(root, 128, epoch, tf)))[0].numpy()
            np.testing.assert_array_equal(first, second)
            records = [{"status": "prediction_ready", "crop": str(root / "crop.png")}]
            actual = next(iter(validation_dataset(records, 160, tf))).numpy()
            expected = tf.keras.applications.mobilenet_v2.preprocess_input(
                tf.image.resize(image, (160, 160), antialias=True)
            ).numpy()
            np.testing.assert_array_equal(actual[0], expected)


if __name__ == "__main__":
    unittest.main()
