"""Lightweight request and calibration-binding checks; no dataset is opened."""

from __future__ import annotations

from io import BytesIO
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from age_intelligence.backend.app import create_app
from age_intelligence.backend.service import BackendSettings, ImageRequestError, decode_image
from age_intelligence.evaluation.interval_calibration import IntervalCalibration
from age_intelligence.inference.calibration_binding import BoundCalibration, sha256_file
from age_intelligence.inference.age_predictor import AgePredictor, AgePredictorConfig
from age_intelligence.inference.face_detection import FaceDetection


def image_bytes(fmt="PNG", size=(32, 24)):
    stream = BytesIO()
    Image.new("RGB", size, "gray").save(stream, format=fmt)
    return stream.getvalue()


class FakeService:
    def __init__(self, settings):
        self.settings = settings

    def predict_bytes(self, data):
        rgb = decode_image(data, self.settings)
        return {"status": "no_face_detected", "age_years": None,
                "image": {"width": rgb.shape[1], "height": rgb.shape[0]}}

    def model_info(self):
        return {"final_test_evaluated": False}


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(service_factory=FakeService))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_and_model_info(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ready")
        self.assertFalse(self.client.get("/api/v1/model-info").json()["final_test_evaluated"])
        self.assertIn("/api/v1/predict", self.client.get("/openapi.json").json()["paths"])

    def test_image_upload_no_face_is_explicit(self):
        response = self.client.post("/api/v1/predict", files={"image": ("x.png", image_bytes())})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["age_years"])
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_invalid_empty_wrong_field_and_multiple_uploads(self):
        for files in ({"image": ("x.jpg", b"not an image")},
                      {"image": ("x.jpg", b"")},
                      {"photo": ("x.png", image_bytes())},
                      [("image", ("a.png", image_bytes())), ("image", ("b.png", image_bytes()))]):
            with self.subTest(files=str(files)[:40]):
                self.assertEqual(self.client.post("/api/v1/predict", files=files).status_code, 400)
        self.assertEqual(self.client.post("/api/v1/predict").status_code, 400)

    def test_unsupported_image(self):
        response = self.client.post("/api/v1/predict", files={"image": ("fake.png", image_bytes("BMP"))})
        self.assertEqual(response.status_code, 415)

    def test_origin_allowlist(self):
        good = self.client.options("/api/v1/predict", headers={
            "Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
        self.assertEqual(good.headers["access-control-allow-origin"], "http://localhost:3000")
        bad = self.client.options("/api/v1/predict", headers={
            "Origin": "https://unconfigured.invalid", "Access-Control-Request-Method": "POST"})
        self.assertNotIn("access-control-allow-origin", bad.headers)

    def test_body_limit_before_parser(self):
        with TestClient(create_app(BackendSettings(max_upload_bytes=100), FakeService)) as client:
            response = client.post("/api/v1/predict", content=b"x" * 66000)
            self.assertEqual(response.status_code, 413)
            response = client.post("/api/v1/predict", files={"image": ("x.png", b"x" * 101)})
            self.assertEqual(response.status_code, 413)

    def test_decoder_limits_and_orientation(self):
        with self.assertRaises(ImageRequestError) as caught:
            decode_image(image_bytes(), BackendSettings(max_image_pixels=10))
        self.assertEqual(caught.exception.status_code, 413)
        stream = BytesIO()
        photo = Image.new("RGB", (12, 20))
        exif = photo.getexif()
        exif[274] = 6
        photo.save(stream, format="JPEG", exif=exif)
        self.assertEqual(decode_image(stream.getvalue(), BackendSettings()).shape, (12, 20, 3))
        stream = BytesIO()
        Image.new("RGB", (8, 8), "red").save(stream, format="PNG", save_all=True,
            append_images=[Image.new("RGB", (8, 8), "blue")])
        with self.assertRaises(ImageRequestError):
            decode_image(stream.getvalue(), BackendSettings())

    def test_startup_failure_and_internal_error(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            with TestClient(create_app(service_factory=lambda _: (_ for _ in ()).throw(ValueError("mismatch")))):
                pass
        with patch.object(FakeService, "predict_bytes", side_effect=RuntimeError("private/path")):
            with self.assertLogs("age_intelligence.backend.app", level="ERROR"):
                response = self.client.post("/api/v1/predict", files={"image": ("x", image_bytes())})
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("private/path", response.text)


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pipeline = {"preprocessing_id": "fixed", "crop_margin_ratio": 0.0,
                         "detector_score_threshold": 0.6, "image_size": 128}
        self.parameters = {"alpha": 0.1, "correction_years": 6.0, "calibration_count": 90,
                           "order_statistic_rank": 82, "lower_quantile": 0.05,
                           "upper_quantile": 0.95, "min_age": 0.0, "max_age": 120.0}
        self.metadata = {"correction": self.parameters.copy(), "pipeline": {
            **self.pipeline, "model_sha256": "model", "detector_model_sha256": "detector"}}
        self.write_fixture()

    def tearDown(self):
        self.temp.cleanup()

    def write_fixture(self):
        for name, value in (("calibrator.json", self.parameters), ("calibration_metadata.json", self.metadata)):
            (self.root / name).write_text(json.dumps(value), encoding="utf-8")
        self.deployment = {"schema_version": 1, "reference": "fixture", "pipeline": self.pipeline,
            "model_sha256": "model", "detector_model_sha256": "detector",
            "calibrator_sha256": sha256_file(self.root / "calibrator.json"),
            "calibration_metadata_sha256": sha256_file(self.root / "calibration_metadata.json")}
        (self.root / "deployment.json").write_text(json.dumps(self.deployment), encoding="utf-8")

    def load(self, **kwargs):
        return BoundCalibration.load(self.root, self.root / "deployment.json",
            kwargs.get("model", "model"), "detector", kwargs.get("pipeline", self.pipeline))

    def test_valid_binding(self):
        self.assertEqual(self.load().calibration.correction_years, 6)
        self.assertFalse(self.load().interpretation()["independent_final_coverage_evaluated"])

    def test_changed_model_pipeline_or_parameter_file_rejected(self):
        with self.assertRaises(ValueError):
            self.load(model="changed")
        with self.assertRaises(ValueError):
            self.load(pipeline={**self.pipeline, "crop_margin_ratio": 0.15})
        (self.root / "calibrator.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.load()

    def test_metadata_disagreement_nonfinite_and_wrong_protocol_rejected(self):
        for change in ("metadata", "nan", "count"):
            with self.subTest(change=change):
                self.setUpFixtureForChange(change)
                with self.assertRaises(ValueError):
                    self.load()

    def setUpFixtureForChange(self, change):
        self.parameters["correction_years"] = float("nan") if change == "nan" else 6.0
        self.parameters["calibration_count"] = 89 if change == "count" else 90
        self.metadata["correction"] = self.parameters.copy()
        if change == "metadata":
            self.metadata["correction"]["correction_years"] = 3.0
        self.write_fixture()


@unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'Optional CORAL research environment requires TensorFlow')
class PredictionIntegrationTests(unittest.TestCase):
    def predictor(self, faces=True):
        import cv2
        import tensorflow as tf
        from types import SimpleNamespace
        predictor = AgePredictor.__new__(AgePredictor)
        predictor.config = AgePredictorConfig(Path("unused"), Path("unused"))
        predictor.tf = tf
        predictor.preprocessing_id = "fixture"
        predictor.model_sha256 = "model"
        predictor.detector_model_sha256 = "detector"
        predictor.detector = SimpleNamespace(_cv2=cv2, detect=lambda _: [
            FaceDetection(0, 0, 20, 20, 0.9), FaceDetection(2, 2, 10, 10, 0.8)] if faces else [])
        predictor.model = lambda *args, **kwargs: np.linspace(4, -8, 120).reshape(1, 120)
        predictor.calibration = BoundCalibration(IntervalCalibration(
            alpha=0.1, correction_years=6.0, calibration_count=90, order_statistic_rank=82,
            lower_quantile=0.05, upper_quantile=0.95, min_age=0.0, max_age=120.0), "fixture", "hash")
        return predictor

    def test_applies_six_year_correction_and_keeps_raw_values(self):
        result = self.predictor().predict_rgb(np.zeros((30, 30, 3), dtype=np.uint8))
        lower, upper = result["raw_interval_years"]
        self.assertEqual(result["calibrated_interval_years"], [max(0, lower - 6), min(120, upper + 6)])
        self.assertTrue(result["calibration_applied"])
        self.assertIn("multiple_faces_detected", result["review_flags"])
        self.assertFalse(result["age_group_probabilities_calibrated"])
        self.assertAlmostEqual(sum(result["age_group_probabilities"].values()), 1)

    def test_no_face_never_produces_an_age_or_interval(self):
        result = self.predictor(False).predict_rgb(np.zeros((30, 30, 3), dtype=np.uint8))
        self.assertIsNone(result["age_years"])
        self.assertIsNone(result["calibrated_interval_years"])
        self.assertFalse(result["calibration_applied"])

    def test_research_raw_mode_stays_uncalibrated(self):
        predictor = self.predictor()
        predictor.calibration = None
        result = predictor.predict_rgb(np.zeros((30, 30, 3), dtype=np.uint8))
        self.assertFalse(result["calibration_applied"])
        self.assertEqual(result["uncertainty_status"], "raw_uncalibrated_interval")


if __name__ == "__main__":
    unittest.main()
