"""Lightweight deployment parity audit; no training/calibration/test manifests."""
from __future__ import annotations

import argparse
import csv
from io import BytesIO
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-image-root", type=Path, required=True)
    parser.add_argument("--demo-url", default="http://127.0.0.1:3000/api/predict")
    args = parser.parse_args()
    import httpx
    import numpy as np
    from PIL import Image, ImageOps
    from age_intelligence.backend.service import BackendSettings, InferenceService, decode_image
    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square
    from scripts.evaluate_agedb_crop_margins import flush_batch

    settings = BackendSettings()
    service = InferenceService(settings)
    predictor = service.predictor
    historical = json.loads((ROOT / "artifacts/crop_margin_validation/crop_margin_summary.json").read_text())
    assert historical["model_sha256"] == predictor.model_sha256
    assert historical["detector_model_sha256"] == predictor.detector_model_sha256
    assert historical["detector_score_threshold"] == .6
    assert historical["input_size"] == [128, 128]
    detector = YuNetFaceDetector(settings.detector_model_path, score_threshold=.6)
    tf = predictor.tf
    model = predictor.model
    captured = {}

    def capture(pixels, training=False):
        captured["tensor"] = np.asarray(pixels).copy()
        output = model(pixels, training=training)
        captured["logits"] = np.asarray(output, dtype=np.float64)
        return output

    predictor.model = capture
    with (ROOT / "artifacts/crop_margin_validation/predictions_margin_0p000.csv").open(newline="") as file:
        rows = list(itertools.islice(csv.DictReader(file), 3))
    checks = []
    for row in rows:
        path = args.validation_image_root / row["filename"]
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
        assert np.array_equal(rgb, decode_image(data, settings))
        faces = detector.detect(rgb)
        assert faces and row["status"] == "prediction_ready"
        crop = crop_face_square(rgb, faces[0], 0.0)
        tensor = tf.image.resize(tf.convert_to_tensor(crop, dtype=tf.float32), (128, 128), antialias=True)
        pixels = tf.keras.applications.mobilenet_v2.preprocess_input(tensor).numpy()
        reference = []
        flush_batch(model, tf, [pixels], [{"filename": row["filename"]}], 0.0, reference)
        actual = service.predict_bytes(data)
        assert np.array_equal(pixels, captured["tensor"][0])
        expected = reference[0]["expected_age"]
        # Independent survival-sum identity for integer ages 0 through 120.
        logits = captured["logits"]
        survival_mean = float(np.sum(1 / (1 + np.exp(-np.clip(logits, -60, 60)))))
        historical_delta = abs(actual["age_years"] - float(row["expected_age"]))
        assert abs(actual["age_years"] - expected) < 1e-6
        assert abs(actual["age_years"] - survival_mean) < 1e-6
        assert historical_delta < 1e-4, historical_delta
        assert actual["age_group"] == row["age_group"]
        face = actual["selected_face"]
        assert all(face[k] == getattr(faces[0], k) for k in ("x", "y", "width", "height"))
        lo, hi = actual["raw_interval_years"]
        assert actual["calibrated_interval_years"] == [max(0, lo - 6), min(120, hi + 6)]
        response = httpx.post(args.demo_url, files={"image": ("development.jpg", data, "image/jpeg")}, timeout=60)
        response.raise_for_status()
        remote = response.json()
        assert remote["model_sha256"] == predictor.model_sha256
        assert abs(remote["age_years"] - actual["age_years"]) < 1e-4
        assert remote["calibrated_interval_years"] == actual["calibrated_interval_years"]
        checks.append({"historical_expected_age": float(row["expected_age"]),
            "reference_evaluator_expected_age": expected, "backend_expected_age": actual["age_years"],
            "demo_proxy_expected_age": remote["age_years"], "historical_absolute_difference": historical_delta,
            "decoded_pixels_identical": True, "model_input_identical": True, "boxes_identical": True,
            "survival_sum_expected_age": survival_mean})
    # EXIF/large input decoding is checked separately, without age-label use.
    stream = BytesIO()
    probe = Image.new("RGB", (1400, 900), "gray")
    exif = probe.getexif(); exif[274] = 6
    probe.save(stream, format="JPEG", exif=exif)
    data = stream.getvalue()
    with Image.open(BytesIO(data)) as image:
        oriented = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
    assert np.array_equal(oriented, decode_image(data, settings))
    assert service.predict_bytes(data)["status"] == "no_face_detected"
    result = {"status": "parity_checks_passed", "sample_count": 3, "checks": checks,
              "model_info": service.model_info(), "exif_large_blank_probe_passed": True,
              "final_test_accessed": False, "calibration_images_accessed": False,
              "model_updated": False, "calibration_refitted": False,
              "scope": "three fixed validation fixtures; wiring parity, not a new accuracy estimate"}
    out = ROOT / "artifacts/demo_parity_audit/result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
