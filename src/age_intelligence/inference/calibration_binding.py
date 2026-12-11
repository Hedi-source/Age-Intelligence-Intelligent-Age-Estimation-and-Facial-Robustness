"""Load an existing calibrator only for its authenticated inference artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from age_intelligence.evaluation.interval_calibration import IntervalCalibration


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class BoundCalibration:
    calibration: IntervalCalibration
    deployment_id: str
    deployment_sha256: str

    @classmethod
    def load(
        cls,
        directory: Path,
        deployment_path: Path,
        model_sha256: str,
        detector_model_sha256: str,
        runtime_pipeline: dict[str, object],
    ) -> "BoundCalibration":
        deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
        if deployment.get("schema_version") != 1:
            raise ValueError("Unsupported calibration deployment schema.")
        if deployment.get("pipeline") != runtime_pipeline:
            raise ValueError("Calibration is incompatible with the current preprocessing pipeline.")
        for key, actual in (("model_sha256", model_sha256), ("detector_model_sha256", detector_model_sha256)):
            if not actual or deployment.get(key) != actual:
                raise ValueError(f"Calibration deployment mismatch: {key}")
        parameters_path = directory / "calibrator.json"
        metadata_path = directory / "calibration_metadata.json"
        for path, key in ((parameters_path, "calibrator_sha256"), (metadata_path, "calibration_metadata_sha256")):
            if sha256_file(path) != deployment.get(key):
                raise ValueError(f"Calibration artifact hash mismatch: {path.name}")
        parameters = json.loads(parameters_path.read_text(encoding="utf-8"))
        required = set(IntervalCalibration.__dataclass_fields__)
        if set(parameters) != required:
            raise ValueError("Unexpected calibration parameters.")
        if any(isinstance(value, bool) or not isinstance(value, (float, int))
               or not math.isfinite(value) for value in parameters.values()):
            raise ValueError("Calibration parameters must be finite numbers.")
        calibration = IntervalCalibration(**parameters)
        if (calibration.alpha != 0.1 or calibration.lower_quantile != 0.05
                or calibration.upper_quantile != 0.95 or calibration.min_age != 0.0
                or calibration.max_age != 120.0 or calibration.calibration_count != 90
                or calibration.order_statistic_rank != 82):
            raise ValueError("Calibration parameters differ from the approved 90-identity protocol.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get("correction", {}).get(key) != value for key, value in parameters.items()):
            raise ValueError("Calibration parameter and metadata files disagree.")
        expected_pipeline_fields = {
            "preprocessing_id": runtime_pipeline["preprocessing_id"],
            "crop_margin_ratio": runtime_pipeline["crop_margin_ratio"],
            "detector_score_threshold": runtime_pipeline["detector_score_threshold"],
            "image_size": runtime_pipeline["image_size"],
            "model_sha256": model_sha256,
            "detector_model_sha256": detector_model_sha256,
        }
        if metadata.get("pipeline") != expected_pipeline_fields:
            raise ValueError("Saved calibration metadata describes another model or preprocessing.")
        return cls(calibration, deployment["reference"], sha256_file(deployment_path))

    def interpretation(self) -> dict[str, object]:
        return {
            "method": "signed_split_conformal",
            "target_coverage": 1.0 - self.calibration.alpha,
            "correction_years": self.calibration.correction_years,
            "calibration_identities": self.calibration.calibration_count,
            "scope": "marginal coverage across exchangeable AgeDB-like identities, one image per identity",
            "independent_final_coverage_evaluated": False,
            "deployment_id": self.deployment_id,
            "deployment_sha256": self.deployment_sha256,
        }
