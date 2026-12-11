"""Controlled, resumable development comparison. Full run is user-executed."""
from __future__ import annotations
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from prepare_mivolo_pilot import BASE, digest
from mivolo_validation_support import PROTOCOL, REFERENCE_SHA, STUDY_SHA, MiVOLOAdapter, band, compare, validate_rows

OUT = ROOT / "artifacts/mivolo_validation_v1"
STUDY = ROOT / "artifacts/resolution_study_v1/study_manifest.json"
REFERENCE = ROOT / "artifacts/crop_margin_validation/predictions_margin_0p000.csv"
SOURCES = ["scripts/evaluate_mivolo_validation.py", "scripts/mivolo_validation_support.py",
           "scripts/prepare_mivolo_pilot.py", "scripts/run_mivolo_pilot.py",
           "src/age_intelligence/inference/face_detection.py"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def fixed_data():
    if digest(STUDY) != STUDY_SHA or digest(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Frozen validation/reference files differ from approved hashes.")
    study = json.loads(STUDY.read_text())
    rows = study["validation_records"]
    with REFERENCE.open(newline="", encoding="utf-8-sig") as f:
        reference = list(csv.DictReader(f))
    validate_rows(rows); validate_rows(reference)
    indexed = {r["filename"]: r for r in reference}
    aligned = []
    for row in rows:
        ref = indexed[row["filename"]]
        if ref["subject_id"] != row["subject_id"] or float(ref["age"]) != row["age"] or ref["status"] != row["status"]:
            raise ValueError("Reference labels/identities/status differ from frozen validation.")
        aligned.append(ref)
    return study, rows, aligned


def contract():
    from run_mivolo_pilot import verify_downloads
    verify_downloads()
    deployment = json.loads((ROOT / "config/reference_deployment.json").read_text())
    for key, relative in [("model_sha256", "artifacts/seed_comparison/coral_seed_43/best_model.keras"),
                           ("detector_model_sha256", "artifacts/models/face_detection_yunet_2023mar.onnx")]:
        if digest(ROOT / relative) != deployment[key]:
            raise ValueError("Reference model/detector changed.")
    return {"protocol": PROTOCOL, "study_sha256": digest(STUDY), "reference_sha256": digest(REFERENCE),
            "source_sha256": {p: digest(ROOT / p) for p in SOURCES},
            "downloads_sha256": digest(BASE / "downloads.json"),
            "environment": {p: importlib.metadata.version(p) for p in ["torch", "torchvision", "timm", "numpy", "Pillow", "opencv-python-headless", "safetensors"]}}


def check_record(record, row):
    if any(record[k] != row[k] for k in ("filename", "subject_id", "age", "source_sha256")):
        raise ValueError("Cached prediction no longer matches frozen row.")
    if record["status"] not in {"prediction_ready", "no_face_detected", "prediction_failed"}:
        raise ValueError("Invalid cached status.")
    import math
    if record["status"] == "prediction_ready" and not math.isfinite(float(record["point_age"])):
        raise ValueError("Invalid cached age.")


def smoke():
    import numpy as np
    from PIL import Image, ImageOps
    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square
    fixtures = json.loads((BASE / "fixture_manifest.json").read_text())
    pilot = json.loads((BASE / "v2_result.json").read_text())
    if pilot["detected_count"] != pilot["fixture_count"] or pilot["fixture_count"] != 8:
        raise ValueError("Pilot fixture indexing is not comparable.")
    model = MiVOLOAdapter()
    detector = YuNetFaceDetector(ROOT / "artifacts/models/face_detection_yunet_2023mar.onnx", score_threshold=.6)
    differences = []
    # Technical parity only; no AgeDB predictions/metrics in this smoke stage.
    for index, row in enumerate(fixtures["rows"][:2]):
        path = Path(fixtures["utk_root"]) / row["filename"]
        if digest(path) != row["sha256"]:
            raise ValueError("Training fixture changed.")
        with Image.open(path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
        faces = detector.detect(rgb)
        if not faces:
            raise ValueError("Smoke fixture detection changed.")
        age = model.predict(crop_face_square(rgb, faces[0], 0.))
        differences.append(abs(age-pilot["predictions"][index]["age"]))
    if max(differences) >= 1e-4:
        raise ValueError("Validation adapter differs from the verified pilot.")
    result = {"training_fixtures": 2, "maximum_pilot_difference_years": max(differences),
              "validation_predictions_made": False, "final_test_accessed": False}
    write_json(OUT / "smoke.json", result); print(json.dumps(result))


def run(image_root):
    import numpy as np
    import psutil
    from PIL import Image, ImageOps
    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square
    study, rows, reference = fixed_data()
    image_root = (image_root or Path(study["agedb_image_root"])).resolve()
    current = contract()
    prepared = json.loads((OUT / "protocol_lock.json").read_text())
    if prepared != current:
        raise ValueError("Source, protocol, artifacts or environment changed; resume is forbidden.")
    model = MiVOLOAdapter()
    detector = YuNetFaceDetector(ROOT / "artifacts/models/face_detection_yunet_2023mar.onnx", score_threshold=.6)
    # Warm up independently of validation labels or images.
    model.predict(np.zeros((128, 128, 3), dtype=np.uint8))
    started = time.perf_counter(); predictions = []
    active_path = OUT / "execution_budget.json"
    previous_seconds = json.loads(active_path.read_text())["active_seconds"] if active_path.exists() else 0.
    try:
        for index, row in enumerate(rows):
            if previous_seconds+time.perf_counter()-started > PROTOCOL["seconds_budget"] or psutil.Process().memory_info().rss > 6*1024**3:
                raise RuntimeError("Resource budget exceeded; preserve partial records and report.")
            path = (image_root / row["filename"]).resolve()
            if not path.is_relative_to(image_root) or digest(path) != row["source_sha256"]:
                raise ValueError("Image path/hash differs from frozen validation; abort.")
            saved = OUT / "records" / f"{index:04d}.json"
            if saved.exists():
                record = json.loads(saved.read_text()); check_record(record, row)
            else:
                record = {k: row[k] for k in ("filename", "subject_id", "age", "source_sha256")}
                before = time.perf_counter()
                record.update(status="prediction_failed", point_age=None, error=None, face_count=None, model_seconds=None)
                try:
                    with Image.open(path) as image:
                        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
                    faces = detector.detect(rgb); record["face_count"] = len(faces)
                    if not faces:
                        record["status"] = "no_face_detected"
                    else:
                        crop = crop_face_square(rgb, faces[0], 0.)
                        model_started = time.perf_counter(); age = model.predict(crop)
                        record.update(status="prediction_ready", point_age=age, model_seconds=time.perf_counter()-model_started,
                                      age_group_from_point=band(age), outside_support=not 0 <= age <= 120)
                except Exception as exc:
                    record.update(error=type(exc).__name__+": "+str(exc))
                record["image_seconds"] = time.perf_counter()-before
                write_json(saved, record)
            predictions.append(record)
            if (index+1) % 100 == 0:
                print(f"Processed {index+1}/{len(rows)}; cached failures are retained.", flush=True)
    finally:
        write_json(active_path, {"active_seconds": previous_seconds+time.perf_counter()-started,
                                "completed_records": len(predictions), "required_records": len(rows)})
    if contract() != prepared:
        raise ValueError("Artifacts changed during execution; do not interpret results.")
    report = compare(reference, predictions)
    memory = psutil.Process().memory_info()
    report.update(protocol=PROTOCOL, preprocessing_difference="shared YuNet zero-margin square; reference TF128 [-1,1], candidate official384 letterbox RGB ImageNet + normalized black body",
                  reference_decoder="CORAL PMF expected age", candidate_decoder="MiVOLO native scalar age, no clipping",
                  source_overlap="public/private pretraining: identity overlap cannot be excluded; development result only",
                  execution=json.loads(active_path.read_text()), peak_working_set_gib=getattr(memory,"peak_wset",memory.rss)/1024**3,
                  timing_scope="image_seconds includes decoding/detection/crop/model; excludes file hash IO; model_seconds includes candidate preprocessing",
                  image_seconds_median=float(np.median([r["image_seconds"] for r in predictions])),
                  image_seconds_p95=float(np.quantile([r["image_seconds"] for r in predictions], .95)),
                  candidate_preprocess_and_forward_seconds_median=float(np.median([r["model_seconds"] for r in predictions if r.get("model_seconds") is not None])) if any(r.get("model_seconds") is not None for r in predictions) else None,
                  outside_support_count=sum(bool(r.get("outside_support")) for r in predictions),
                  final_test_accessed=False, calibration_data_accessed=False)
    write_json(OUT / "comparison.json", report)
    with (OUT / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        fields=sorted(set().union(*(r.keys() for r in predictions)))
        writer=csv.DictWriter(file, fieldnames=fields);writer.writeheader();writer.writerows(predictions)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Completed development comparison: {OUT / 'comparison.json'}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "smoke", "run"], required=True)
    parser.add_argument("--image-root", type=Path)
    args=parser.parse_args()
    if args.stage == "prepare":
        fixed_data(); value=contract(); path=OUT / "protocol_lock.json"
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError("Existing protocol lock differs; do not overwrite it.")
        write_json(path,value); print("Frozen metadata verified: 3406 validation images / 115 identities. No validation inference run.")
    elif args.stage == "smoke": smoke()
    else: run(args.image_root)


if __name__ == "__main__": main()
