"""Inference components for the end-to-end age-estimation pipeline."""

from age_intelligence.inference.face_detection import FaceDetection, YuNetFaceDetector

__all__ = ["FaceDetection", "YuNetFaceDetector"]
