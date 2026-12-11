"""Check the real calibrated backend on ONE developer-supplied development image.

Never supply a final-test or reserved calibration image. This checks wiring,
not accuracy, coverage, or population-level performance.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/backend_smoke/result.json")
    args = parser.parse_args()
    from PIL import Image
    from fastapi.testclient import TestClient
    from age_intelligence.backend.app import create_app

    started = time.perf_counter()
    with TestClient(create_app()) as client:
        health = client.get("/health")
        info = client.get("/api/v1/model-info")
        assert health.status_code == info.status_code == 200
        assert info.json()["uncertainty"]["correction_years"] == 6.0
        assert not info.json()["final_test_evaluated"]
        prediction_started = time.perf_counter()
        response = client.post("/api/v1/predict", files={"image": (
            "development.jpg", args.development_image.read_bytes(), "image/jpeg")})
        prediction_seconds = time.perf_counter() - prediction_started
        assert response.status_code == 200, response.text
        prediction = response.json()
        assert prediction["status"] == "prediction_ready", "Use a development image with a detectable face."
        assert prediction["calibration_applied"]
        raw = prediction["raw_interval_years"]
        assert prediction["calibrated_interval_years"] == [max(0, raw[0] - 6), min(120, raw[1] + 6)]
        blank = BytesIO()
        Image.new("RGB", (128, 128), "gray").save(blank, format="PNG")
        no_face = client.post("/api/v1/predict", files={"image": ("blank.png", blank.getvalue())})
        assert no_face.status_code == 200
        assert no_face.json()["status"] == "no_face_detected"
        assert no_face.json()["age_years"] is None
        bad = client.post("/api/v1/predict", files={"image": ("bad.jpg", b"not an image")})
        assert bad.status_code == 400
        summary = {
            "purpose": "software wiring only; no model fitting or dataset-level evaluation",
            "development_image_source": "user-supplied development image; path and image not persisted",
            "startup_and_checks_seconds": time.perf_counter() - started,
            "first_prediction_seconds": prediction_seconds,
            "model_info": info.json(), "prediction": prediction,
            "blank_status": no_face.json()["status"], "invalid_upload_http_status": bad.status_code,
            "final_test_accessed": False, "calibration_images_accessed": False,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
