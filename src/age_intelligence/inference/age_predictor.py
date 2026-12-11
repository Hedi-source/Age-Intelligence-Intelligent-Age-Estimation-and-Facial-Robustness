"""End-to-end face detection and CORAL age prediction for one image."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from age_intelligence.evaluation.interval_calibration import (
    apply_interval_calibration,
    ordinal_age_distribution,
    raw_equal_tailed_intervals,
)
from age_intelligence.inference.calibration_binding import BoundCalibration
from age_intelligence.inference.face_detection import (
    FaceDetection,
    YuNetFaceDetector,
    crop_face_square,
)


AGE_GROUPS = (
    (0, 12, "0-12"),
    (13, 19, "13-19"),
    (20, 39, "20-39"),
    (40, 59, "40-59"),
    (60, 120, "60+"),
)


def preprocessing_id(margin_ratio: float, detector_score_threshold: float) -> str:
    """Stable identifier for crop settings that affect the prediction input."""
    if not np.isfinite(margin_ratio) or margin_ratio < 0.0:
        raise ValueError("margin_ratio must be finite and non-negative.")
    if not np.isfinite(detector_score_threshold) or not 0.0 < detector_score_threshold < 1.0:
        raise ValueError("detector_score_threshold must be between 0 and 1.")
    margin = f"{margin_ratio:.6f}".replace(".", "p")
    threshold = f"{detector_score_threshold:.6f}".replace(".", "p")
    return f"yunet2023mar_thr_{threshold}_square_margin_{margin}_max1280_rgb128_mobilenetv2_v1"


def age_group_probabilities(pmf: np.ndarray) -> dict[str, float]:
    """Aggregate integer-age probability mass into the project's fixed bands."""
    distribution = np.asarray(pmf, dtype=np.float64).reshape(-1)
    if distribution.shape != (121,) or not np.isfinite(distribution).all():
        raise ValueError("Expected a finite age PMF over integer ages 0 through 120.")
    if np.any(distribution < -1e-10) or not np.isclose(distribution.sum(), 1.0, atol=1e-6):
        raise ValueError("Age PMF must be non-negative and sum to one.")
    return {
        label: float(distribution[lower : upper + 1].sum())
        for lower, upper, label in AGE_GROUPS
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class AgePredictorConfig:
    model_path: Path
    detector_model_path: Path
    image_size: int = 128
    crop_margin_ratio: float = 0.0
    detector_score_threshold: float = 0.60
    threads: int = 4
    calibration_directory: Path | None = None
    deployment_manifest: Path | None = None


class AgePredictor:
    """CPU inference shared by development tools, CLI and the calibrated backend."""

    def __init__(
        self,
        config: AgePredictorConfig,
        detector: Any | None = None,
        model: Any | None = None,
    ) -> None:
        if config.image_size != 128:
            raise ValueError("The selected CORAL checkpoint requires 128x128 input crops.")
        if config.threads < 1:
            raise ValueError("threads must be positive.")
        self.config = config
        if not np.isfinite(config.crop_margin_ratio) or config.crop_margin_ratio < 0.0:
            raise ValueError("crop_margin_ratio must be finite and non-negative.")
        self.preprocessing_id = preprocessing_id(
            config.crop_margin_ratio, config.detector_score_threshold
        )

        import tensorflow as tf

        self.tf = tf
        try:
            tf.config.threading.set_intra_op_parallelism_threads(config.threads)
            tf.config.threading.set_inter_op_parallelism_threads(max(1, config.threads // 2))
        except RuntimeError:
            # A host application may have initialized TensorFlow before this
            # predictor is constructed; in that case its thread pool is locked.
            pass

        if model is None:
            if not config.model_path.is_file():
                raise FileNotFoundError(f"Age model not found: {config.model_path}")
            # Register the project's custom CORAL layer for .keras loading.
            from age_intelligence.models import coral_age as _coral_age  # noqa: F401

            model = tf.keras.models.load_model(config.model_path, compile=False)
        self.model = model
        if detector is None:
            detector = YuNetFaceDetector(
                config.detector_model_path,
                score_threshold=config.detector_score_threshold,
            )
        self.detector = detector
        self.model_sha256 = (
            _sha256_file(config.model_path) if config.model_path.is_file() else None
        )
        self.detector_model_sha256 = (
            _sha256_file(config.detector_model_path)
            if config.detector_model_path.is_file()
            else None
        )
        self.calibration: BoundCalibration | None = None
        if config.calibration_directory is not None:
            manifest = config.deployment_manifest
            if manifest is None:
                manifest = Path(__file__).resolve().parents[3] / "config/reference_deployment.json"
            self.calibration = BoundCalibration.load(
                config.calibration_directory, manifest,
                self.model_sha256, self.detector_model_sha256, self.pipeline_contract(),
            )

    def pipeline_contract(self) -> dict[str, object]:
        return {
            "preprocessing_id": self.preprocessing_id,
            "image_size": self.config.image_size,
            "crop_margin_ratio": self.config.crop_margin_ratio,
            "detector_score_threshold": self.detector.score_threshold,
            "detector_nms_threshold": self.detector.nms_threshold,
            "detector_top_k": self.detector.top_k,
            "detector_max_side": self.detector.MAX_DETECTION_SIDE,
            "selection": "largest_box_area",
            "orientation": "pillow_exif_transpose",
            "color": "RGB_uint8_detector_BGR",
            "crop": "square_max_box_dimension_black_pad",
            "resize": "tensorflow_bilinear_antialias",
            "normalization": "mobilenet_v2_minus_one_to_one",
            "point_decoder": "expected_age",
            "interval": "discrete_equal_tailed_pmf",
        }

    def predict_rgb(self, image_rgb: np.ndarray) -> dict[str, object]:
        """Predict age and derived age group; never call raw quantiles calibrated."""
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("Expected a non-empty RGB image with shape (height, width, 3).")
        if image.dtype != np.uint8:
            raise ValueError("Input image must be uint8 RGB pixels in [0, 255].")

        detections = self.detector.detect(image)
        if not detections:
            return {
                "status": "no_face_detected",
                "age_years": None,
                "age_years_median": None,
                "age_group": None,
                "age_group_probabilities": None,
                "raw_interval_years": None,
                "calibrated_interval_years": None,
                "uncertainty_status": "unavailable_without_a_face",
                "interval_width_years": None,
                "face_count": 0,
                "selected_face": None,
                "quality_signals": None,
                "review_flags": ["no_face_detected"],
                "preprocessing_id": self.preprocessing_id,
                "model_sha256": self.model_sha256,
                "detector_model_sha256": self.detector_model_sha256,
                "calibration_applied": False,
                "calibration_available": self.calibration is not None,
                "raw_interval_width_years": None,
                "interval_empty": False,
                "uncertainty": self.calibration.interpretation() if self.calibration else None,
                "age_group_probabilities_calibrated": False,
            }

        selected = detections[0]
        crop = crop_face_square(image, selected, self.config.crop_margin_ratio)
        tf = self.tf
        tensor = tf.convert_to_tensor(crop, dtype=tf.float32)
        tensor = tf.image.resize(
            tensor, (self.config.image_size, self.config.image_size), antialias=True
        )
        tensor = tf.keras.applications.mobilenet_v2.preprocess_input(tensor)
        logits = np.asarray(
            self.model(np.expand_dims(tensor.numpy(), axis=0), training=False),
            dtype=np.float64,
        )
        if logits.shape != (1, 120):
            raise ValueError(f"Unexpected CORAL output shape: {logits.shape}; expected (1, 120).")

        expected, median, raw_lower, raw_upper = raw_equal_tailed_intervals(logits)
        pmf, _ = ordinal_age_distribution(logits)
        group_probabilities = age_group_probabilities(pmf[0])
        predicted_group = max(group_probabilities, key=group_probabilities.get)
        warnings = ["multiple_faces_detected"] if len(detections) > 1 else []
        height, width = image.shape[:2]
        visible_box_area = max(0.0, min(width, selected.x + selected.width) - max(0.0, selected.x)) * max(
            0.0, min(height, selected.y + selected.height) - max(0.0, selected.y)
        )
        quality_signals = self._quality_signals(crop, selected, visible_box_area, width * height)

        result = {
            "status": "prediction_ready",
            "age_years": float(expected[0]),
            "age_years_median": float(median[0]),
            "age_group": predicted_group,
            "age_group_probabilities": group_probabilities,
            "raw_interval_years": [float(raw_lower[0]), float(raw_upper[0])],
            "calibrated_interval_years": None,
            "uncertainty_status": "raw_uncalibrated_interval",
            "interval_width_years": float(raw_upper[0] - raw_lower[0]),
            "face_count": len(detections),
            "selected_face": {
                "x": float(selected.x),
                "y": float(selected.y),
                "width": float(selected.width),
                "height": float(selected.height),
                "detector_score": float(selected.score),
            },
            "quality_signals": quality_signals,
            "review_flags": warnings,
            "preprocessing_id": self.preprocessing_id,
            "model_sha256": self.model_sha256,
            "detector_model_sha256": self.detector_model_sha256,
            "calibration_applied": False,
            "calibration_available": self.calibration is not None,
            "raw_interval_width_years": float(raw_upper[0] - raw_lower[0]),
            "interval_empty": False,
            "uncertainty": None,
            "age_group_probabilities_calibrated": False,
        }
        if self.calibration is not None:
            lower, upper, fallbacks, empty_count = apply_interval_calibration(
                raw_lower, raw_upper, self.calibration.calibration
            )
            result.update({
                "calibration_applied": True,
                "uncertainty_status": "empty_calibrated_interval" if empty_count else "conformal_interval_available",
                "calibrated_interval_years": None if empty_count else [float(lower[0]), float(upper[0])],
                "interval_width_years": float(max(0.0, upper[0] - lower[0])),
                "interval_empty": bool(empty_count),
                "uncertainty": self.calibration.interpretation(),
            })
            if fallbacks:
                result["review_flags"].append("negative_correction_raw_interval_fallback")
            if empty_count:
                result["review_flags"].append("empty_calibrated_interval")
        return result

    def predict_file(self, image_path: str | Path) -> dict[str, object]:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
        result = self.predict_rgb(rgb)
        result["input_name"] = path.name
        return result

    def _quality_signals(
        self,
        crop: np.ndarray,
        detection: FaceDetection,
        visible_box_area: float,
        image_area: int,
    ) -> dict[str, float | int]:
        cv2 = self.detector._cv2
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        return {
            "face_width_px": int(round(detection.width)),
            "face_height_px": int(round(detection.height)),
            "face_area_fraction": float(visible_box_area / image_area),
            "detector_score": float(detection.score),
            "crop_gray_mean": float(np.mean(gray)),
            "crop_gray_std": float(np.std(gray)),
            "crop_laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        }
