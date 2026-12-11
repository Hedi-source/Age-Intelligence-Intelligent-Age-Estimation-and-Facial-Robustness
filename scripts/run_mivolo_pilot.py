"""Bounded CPU feasibility pilot. Never reads AgeDB/calibration/test data."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/mivolo_pilot"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_mivolo_pilot import CANDIDATES, EXPECTED_V2_SHA256, digest


def protected_hashes():
    deployment = json.loads((ROOT / "config/reference_deployment.json").read_text())
    paths = {
        "model_sha256": ROOT / "artifacts/seed_comparison/coral_seed_43/best_model.keras",
        "detector_model_sha256": ROOT / "artifacts/models/face_detection_yunet_2023mar.onnx",
        "calibrator_sha256": ROOT / "artifacts/age_interval_calibration/coral_seed_43_full_image/calibrator.json",
        "calibration_metadata_sha256": ROOT / "artifacts/age_interval_calibration/coral_seed_43_full_image/calibration_metadata.json",
    }
    hashes = {key: digest(path) for key, path in paths.items()}
    if any(hashes[key] != deployment[key] for key in hashes):
        raise ValueError("Reference artifacts changed; stop pilot.")
    return hashes


def prepare(utk_root):
    if utk_root is None:
        raise ValueError("--utk-root is required for preparation.")
    manifest = ROOT / "work/utkface/manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        # Age values are not used for selection, checks or metrics.
        rows = [{"filename": row["filename"], "sha256": row["sha256"]} for row in csv.DictReader(stream)]
    selected = sorted(rows, key=lambda row: hashlib.sha256(("mivolo-pilot-2026:"+row["filename"]).encode()).hexdigest())[:8]
    for row in selected:
        relative = Path(row["filename"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe training-image path.")
        if digest(utk_root / relative) != row["sha256"]:
            raise ValueError("Training-image hash mismatch.")
    result = {"selection": "first eight SHA256-ranked cleaned UTKFace training files; fixed key mivolo-pilot-2026",
              "utk_root": str(utk_root.resolve()), "manifest_sha256": digest(manifest),
              "rows": selected, "protected_hashes": protected_hashes()}
    out = BASE / "fixture_manifest.json"
    if out.exists() and json.loads(out.read_text()) != result:
        raise ValueError("Existing fixtures differ; do not silently overwrite.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Prepared eight training fixtures without age-based selection.")


def verify_downloads():
    manifest = json.loads((BASE / "downloads.json").read_text())
    for key, record in manifest["artifacts"].items():
        path = None
        if key.startswith("source/"):
            path = BASE / "upstream" / key[len("source/"):]
        elif key.startswith("v2/") and key != "v2/weights":
            path = BASE / "weights/v2" / key[len("v2/"):]
        if path is not None and record["status"] == "downloaded":
            if digest(path) != record["sha256"]:
                raise ValueError("Upstream source/configuration changed.")
    return manifest


def worker(candidate):
    started = time.perf_counter()
    fixture = json.loads((BASE / "fixture_manifest.json").read_text())
    assert fixture["protected_hashes"] == protected_hashes()
    downloads = verify_downloads()["artifacts"]
    key = "v2/weights" if candidate == "v2" else candidate
    if downloads.get(key, {}).get("status") != "downloaded":
        raise ValueError(f"Checkpoint unavailable: {candidate}; no random-weight substitute.")
    import cv2
    import numpy as np
    import psutil
    import torch
    from PIL import Image, ImageOps
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.manual_seed(2026)
    sys.path.insert(0, str(BASE / "upstream"))
    from mivolo.model.create_timm_model import create_model
    from mivolo.data.misc import prepare_classification_images
    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square
    weight_path = BASE / "weights/v2/model.safetensors" if candidate == "v2" else BASE / "weights" / (candidate+".pth.tar")
    assert digest(weight_path) == downloads[key]["sha256"]
    if candidate == "v2" and digest(weight_path) != EXPECTED_V2_SHA256:
        raise ValueError("V2 checkpoint differs from the pinned publisher hash.")
    load_started = time.perf_counter()
    if candidate == "v2":
        config = json.loads((BASE / "weights/v2/config.json").read_text())
        assert config["in_chans"] == 6 and config["input_size"] == 384
        state = load_file(str(weight_path), device="cpu")
        prefix = "mivolo.model."
        assert all(name.startswith(prefix) for name in state)
        state = {name[len(prefix):]: value for name, value in state.items()}
        model = create_model(config["model_name"], pretrained=False, num_classes=3, in_chans=6)
        model.load_state_dict(state, strict=True)
        size, channels, age_column = 384, 6, 2
        min_age, max_age, avg_age = config["min_age"], config["max_age"], config["avg_age"]
    else:
        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"]
        size = int(state["pos_embed"].shape[1]) * 16
        only_age = checkpoint["no_gender"]
        channels = 6 if "patch_embed.conv1.0.weight" in state else 3
        assert channels == 3, "A face-only pilot must load a face-only checkpoint."
        model = create_model(f"mivolo_d1_{size}", pretrained=False, num_classes=1 if only_age else 3, in_chans=3)
        state = {key: value for key, value in state.items() if "fds." not in key}
        model.load_state_dict(state, strict=True)
        age_column = 0 if only_age else 2
        min_age, max_age, avg_age = checkpoint["min_age"], checkpoint["max_age"], checkpoint["avg_age"]
    model = model.float().eval()
    load_seconds = time.perf_counter() - load_started
    official = None
    if candidate == "v2":
        # Cross-check the minimal adapter against the pinned, inspected official
        # HF wrapper, including its metadata-based age denormalization.
        os.environ["HF_HOME"] = str(BASE / "hf_cache")
        from transformers import AutoModelForImageClassification
        official = AutoModelForImageClassification.from_pretrained(
            str(BASE / "weights/v2"), trust_remote_code=True,
            local_files_only=True, torch_dtype=torch.float32).cpu().eval()
    detector = YuNetFaceDetector(ROOT / "artifacts/models/face_detection_yunet_2023mar.onnx", score_threshold=.6)
    mean = np.array([.485, .456, .406]); std = np.array([.229, .224, .225])
    # Missing body means black RGB input followed by normalization, NOT zero
    # already-normalized features. This matches the official None path.
    body = prepare_classification_images([None], size)
    assert np.allclose(body.numpy()[0, :, 0, 0], -mean / std)
    red = np.zeros((size, size, 3), dtype=np.uint8); red[:, :, 2] = 255
    red_tensor = prepare_classification_images([red], size)
    assert np.allclose(red_tensor.numpy()[0, :, 0, 0], (np.array([1., 0., 0.]) - mean) / std)
    timings, predictions, failed = [], [], 0
    with torch.inference_mode():
        for row in fixture["rows"]:
            if time.perf_counter()-started > 180 or psutil.Process().memory_info().rss > 6*1024**3:
                raise RuntimeError("Pilot resource budget exceeded.")
            path = Path(fixture["utk_root"]) / row["filename"]
            assert digest(path) == row["sha256"]
            with Image.open(path) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
            faces = detector.detect(rgb)
            if not faces:
                failed += 1
                continue
            crop = crop_face_square(rgb, faces[0], 0.0)
            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            pixels = prepare_classification_images([bgr], size)
            inputs = torch.cat([pixels, body], dim=1) if channels == 6 else pixels
            assert inputs.dtype == torch.float32 and torch.isfinite(inputs).all()
            warm = model(inputs)
            assert warm.shape == (1, 1 if age_column == 0 else 3)
            if official is not None:
                native = official(faces_input=pixels, body_input=body)
                assert torch.allclose(warm, native.head_outputs, atol=1e-6, rtol=1e-6)
                decoded = warm[0, age_column] * (max_age-min_age) + avg_age
                assert abs(float(decoded)-float(native.age_output.reshape(-1)[0])) < 1e-4
            repeated = []
            for _ in range(3):
                before = time.perf_counter(); output = model(inputs); timings.append(time.perf_counter()-before)
                age = float(output[0, age_column]) * (max_age-min_age) + avg_age
                assert np.isfinite(age)
                repeated.append(age)
            assert max(repeated)-min(repeated) < 1e-4
            predictions.append({"age": repeated[0], "repeat_range_years": max(repeated)-min(repeated)})
    if not predictions:
        raise ValueError("No detected fixture faces; feasibility not established.")
    memory = psutil.Process().memory_info()
    result = {"status": "pilot_completed_no_accuracy_claim", "candidate": candidate,
              "device": "cpu", "precision": "float32", "torch": torch.__version__,
              "input_size": size, "input_channels": channels,
              "strict_weight_load": True, "weight_sha256": digest(weight_path),
              "official_wrapper_parity": official is not None,
              "parameter_count": sum(x.numel() for x in model.parameters()),
              "fixture_count": 8, "detected_count": len(predictions), "no_face_count": failed,
              "preprocessing": "fixed YuNet square-zero-margin crop + official BGR letterbox/normalization",
              "body_policy": "official normalized black image" if channels == 6 else "not applicable",
              "latency_scope": "warmed model forward only, batch one, four threads, three repeats per detected fixture",
              "median_forward_seconds": statistics.median(timings), "p95_forward_seconds": float(np.quantile(timings, .95)),
              "load_seconds": load_seconds, "process_seconds": time.perf_counter()-started,
              "peak_working_set_gib": getattr(memory, "peak_wset", memory.rss) / 1024**3,
              "memory_scope": "whole pilot process including two model instances for wrapper parity",
              "color_and_missing_body_checks_passed": True, "predictions": predictions,
              "reference_preserved": fixture["protected_hashes"] == protected_hashes(),
              "final_test_accessed": False, "calibration_images_accessed": False,
              "age_labels_used_for_metrics": False}
    out = BASE / f"{candidate}_result.json"; out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "run"], required=True)
    parser.add_argument("--utk-root", type=Path)
    parser.add_argument("--candidate", choices=["v2", *CANDIDATES], default="v2")
    args = parser.parse_args()
    if args.stage == "prepare": prepare(args.utk_root)
    else: worker(args.candidate)


if __name__ == "__main__":
    main()
