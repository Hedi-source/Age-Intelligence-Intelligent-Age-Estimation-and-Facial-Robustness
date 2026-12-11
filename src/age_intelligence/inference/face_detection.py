"""CPU face detection and deterministic square face crops using OpenCV YuNet."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FaceDetection:
    """One YuNet detection in image pixel coordinates."""

    x: float
    y: float
    width: float
    height: float
    score: float
    landmarks: tuple[tuple[float, float], ...] = ()

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


class YuNetFaceDetector:
    """OpenCV's lightweight YuNet detector; it runs on CPU by default."""

    MAX_DETECTION_SIDE = 1280

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YuNet ONNX model not found: {self.model_path}")
        if not 0.0 < score_threshold < 1.0:
            raise ValueError("score_threshold must be between 0 and 1.")
        if not 0.0 < nms_threshold < 1.0 or top_k < 1:
            raise ValueError("nms_threshold and top_k must be positive and valid.")

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "Face detection requires opencv-python-headless. Install the pinned "
                "project requirements first."
            ) from exc

        self._cv2 = cv2
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """Return detections sorted by descending box area.

        YuNet expects BGR input and an input size matching the current image.
        Its score is a face-detection score, not age-prediction confidence.
        """
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("Expected a non-empty RGB image with shape (height, width, 3).")
        if image.dtype != np.uint8:
            raise ValueError("YuNet input must be uint8 RGB pixels in [0, 255].")

        height, width = image.shape[:2]
        scale = min(1.0, self.MAX_DETECTION_SIDE / max(height, width))
        if scale < 1.0:
            detection_image = self._cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=self._cv2.INTER_AREA,
            )
        else:
            detection_image = image
        det_height, det_width = detection_image.shape[:2]
        self._detector.setInputSize((det_width, det_height))
        bgr = self._cv2.cvtColor(
            np.ascontiguousarray(detection_image), self._cv2.COLOR_RGB2BGR
        )
        _, rows = self._detector.detect(bgr)
        if rows is None:
            return []

        detections: list[FaceDetection] = []
        inverse_scale_x = width / det_width
        inverse_scale_y = height / det_height
        for row in rows:
            landmarks = tuple(
                (float(row[index]), float(row[index + 1]))
                for index in range(4, 14, 2)
            )
            detections.append(
                FaceDetection(
                    x=float(row[0] * inverse_scale_x),
                    y=float(row[1] * inverse_scale_y),
                    width=float(row[2] * inverse_scale_x),
                    height=float(row[3] * inverse_scale_y),
                    score=float(row[14]),
                    landmarks=landmarks,
                )
            )
        return sorted(detections, key=lambda item: item.area, reverse=True)


def crop_face_square(
    image_rgb: np.ndarray,
    detection: FaceDetection,
    margin_ratio: float = 0.15,
) -> np.ndarray:
    """Crop a padded square around the detected box, padding image edges black.

    This is a provisional preprocessing choice. It must be validated on the
    AgeDB development split before the model or its interval calibrator is
    declared final.
    """
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a non-empty RGB image with shape (height, width, 3).")
    if image.dtype != np.uint8:
        raise ValueError("Image must contain uint8 RGB pixels in [0, 255].")
    if not math.isfinite(margin_ratio) or margin_ratio < 0.0 or margin_ratio > 1.0:
        raise ValueError("margin_ratio must be finite and between 0 and 1.")
    if (
        not all(math.isfinite(value) for value in (
            detection.x, detection.y, detection.width, detection.height
        ))
        or detection.width <= 0.0
        or detection.height <= 0.0
    ):
        raise ValueError("Detection box must have finite positive width and height.")

    side = max(1, int(math.ceil(max(detection.width, detection.height) * (1.0 + 2.0 * margin_ratio))))
    center_x = detection.x + detection.width / 2.0
    center_y = detection.y + detection.height / 2.0
    left = int(math.floor(center_x - side / 2.0))
    top = int(math.floor(center_y - side / 2.0))
    crop = Image.fromarray(image.astype(np.uint8, copy=False), mode="RGB").crop(
        (left, top, left + side, top + side)
    )
    result = np.asarray(crop, dtype=np.uint8)
    if result.shape != (side, side, 3):
        raise RuntimeError("Square crop construction returned an unexpected shape.")
    return result
