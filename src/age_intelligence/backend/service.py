"""Bounded image decoding and serialized, calibrated CPU inference."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from age_intelligence.inference.age_predictor import AgePredictor, AgePredictorConfig

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class BackendSettings:
    model_path: Path = ROOT / "artifacts/seed_comparison/coral_seed_43/best_model.keras"
    detector_model_path: Path = ROOT / "artifacts/models/face_detection_yunet_2023mar.onnx"
    calibration_directory: Path = ROOT / "artifacts/age_interval_calibration/coral_seed_43_full_image"
    deployment_manifest: Path = ROOT / "config/reference_deployment.json"
    threads: int = 4
    max_upload_bytes: int = 8 * 1024 * 1024
    max_image_pixels: int = 16_000_000
    allowed_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")

    def __post_init__(self) -> None:
        if self.threads < 1 or self.max_upload_bytes < 1 or self.max_image_pixels < 1:
            raise ValueError("Thread and image limits must be positive.")
        if "*" in self.allowed_origins:
            raise ValueError("Specify individual frontend origins rather than '*'.")


class ImageRequestError(ValueError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def decode_image(data: bytes, settings: BackendSettings) -> np.ndarray:
    if not data:
        raise ImageRequestError(400, "The image is empty.")
    if len(data) > settings.max_upload_bytes:
        raise ImageRequestError(413, "Image exceeds the upload size limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ImageRequestError(415, "Use a JPEG, PNG, or WebP image.")
                if getattr(image, "n_frames", 1) != 1:
                    raise ImageRequestError(415, "Animated images are not supported.")
                if image.width * image.height > settings.max_image_pixels:
                    raise ImageRequestError(413, "Image exceeds the pixel limit.")
                return np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
    except ImageRequestError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ImageRequestError(413, "Image exceeds the pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageRequestError(400, "The uploaded file is not a decodable image.") from exc


class InferenceService:
    def __init__(self, settings: BackendSettings):
        self.settings = settings
        self.predictor = AgePredictor(AgePredictorConfig(
            model_path=settings.model_path,
            detector_model_path=settings.detector_model_path,
            threads=settings.threads,
            calibration_directory=settings.calibration_directory,
            deployment_manifest=settings.deployment_manifest,
        ))
        self._lock = Lock()

    def predict_bytes(self, data: bytes) -> dict[str, object]:
        # Decode inside the same lock to bound concurrent decoded-image memory.
        # YuNet's mutable input dimensions also require serialized access.
        with self._lock:
            rgb = decode_image(data, self.settings)
            result = self.predictor.predict_rgb(rgb)
            result["image"] = {"width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                               "coordinates": "exif_oriented_pixels"}
            return result

    def model_info(self) -> dict[str, object]:
        predictor = self.predictor
        return {
            "model_sha256": predictor.model_sha256,
            "detector_model_sha256": predictor.detector_model_sha256,
            "pipeline": predictor.pipeline_contract(),
            "uncertainty": predictor.calibration.interpretation(),
            "quality_signals_are_confidence": False,
            "automatic_quality_abstention_enabled": False,
            "age_group_probabilities_calibrated": False,
            "final_test_evaluated": False,
            "max_upload_bytes": self.settings.max_upload_bytes,
            "max_image_pixels": self.settings.max_image_pixels,
        }
