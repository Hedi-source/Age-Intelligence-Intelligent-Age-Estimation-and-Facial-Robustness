"""Prepare, train, and compare the approved 128/160 study in separate stages.

Full stages are intended for explicit user execution. Unit/smoke verification is
provided separately and does not run these stages or access calibration/test data.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.resolution_study_support import (
    EpochSelection, ExecutionBudget, INPUT_HASHES, PROTOCOL, clean_criteria_pass, corruption_guard, protocol_hash,
    process_memory, sha256_file, transfer_reference, validate_table, weight_digest,
    write_json, write_predictions,
)

SOURCE_FILES = (
    "scripts/run_resolution_study.py", "scripts/resolution_study_support.py",
    "scripts/compare_full_image_age_models.py", "scripts/evaluate_agedb_robustness.py",
    "src/age_intelligence/models/coral_age.py", "src/age_intelligence/models/mobilenet_age.py",
    "src/age_intelligence/inference/face_detection.py",
    "src/age_intelligence/inference/age_predictor.py",
    "src/age_intelligence/evaluation/interval_calibration.py",
    "src/age_intelligence/evaluation/age_metrics.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "train", "compare"), required=True)
    parser.add_argument("--arm", type=int, choices=(128, 160))
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts" / "resolution_study_v1")
    parser.add_argument("--utk-image-root", type=Path)
    parser.add_argument("--agedb-image-root", type=Path)
    return parser.parse_args()


def fixed_paths() -> dict[str, Path]:
    return {
        "model": ROOT / "artifacts/seed_comparison/coral_seed_43/best_model.keras",
        "detector": ROOT / "artifacts/models/face_detection_yunet_2023mar.onnx",
        "validation": ROOT / "artifacts/seed_comparison/coral_seed_43/agedb_validation_predictions.csv",
        "reference_predictions": ROOT / "artifacts/crop_margin_validation/predictions_margin_0p000.csv",
        "training_manifest": ROOT / "work/utkface/manifest.csv",
    }


def check_inputs() -> dict[str, str]:
    for key, path in fixed_paths().items():
        if not path.is_file() or sha256_file(path) != INPUT_HASHES[key]:
            raise ValueError(f"Missing or changed frozen {key}: {path}")
    return {path: sha256_file(ROOT / path) for path in SOURCE_FILES}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def safe_image(root: Path, filename: str) -> Path:
    relative = Path(filename)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Image filenames must be safe relative paths.")
    return root / relative


def prepare(args: argparse.Namespace, fingerprints: dict) -> None:
    from age_intelligence.inference.face_detection import YuNetFaceDetector, crop_face_square
    from scripts.evaluate_agedb_crop_margins import load_validation_records
    from scripts.compare_full_image_age_models import read_rows

    if args.utk_image_root is None or args.agedb_image_root is None:
        raise ValueError("prepare requires both image-root arguments.")
    args.output_root.mkdir(parents=True, exist_ok=False)
    with ExecutionBudget(args.output_root) as budget:
        paths = fixed_paths()
        records, _ = load_validation_records(paths["validation"])
        if len(records) != 3406 or len({row["subject_id"] for row in records}) != 115:
            raise ValueError("Only the fixed 3,406-image, 115-identity validation selection is supported.")
        reference = read_rows(paths["reference_predictions"])
        if {row["filename"] for row in records} != reference.keys():
            raise ValueError("Validation images differ from reference predictions.")
        detector = YuNetFaceDetector(paths["detector"], score_threshold=0.60)
        cache = args.output_root / "validation_crops"
        cache.mkdir()
        cached = []
        for index, row in enumerate(records):
            budget.check()
            image_path = safe_image(args.agedb_image_root, row["filename"])
            image_hash = sha256_file(image_path)
            with Image.open(image_path) as opened:
                rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
            detections = detector.detect(rgb)
            status = "prediction_ready" if detections else "no_face_detected"
            expected = reference[row["filename"]]
            if (status != expected["status"] or row["subject_id"] != expected["subject_id"]
                    or float(row["age"]) != float(expected["age"])):
                raise ValueError("Frozen validation pipeline differs from saved reference.")
            item = {**row, "status": status, "source_sha256": image_hash}
            if detections:
                crop_path = cache / f"{index:04d}.png"
                Image.fromarray(crop_face_square(rgb, detections[0], 0.0)).save(crop_path)
                item.update({"crop": str(crop_path.resolve()), "crop_sha256": sha256_file(crop_path)})
            cached.append(item)
        with paths["training_manifest"].open(encoding="utf-8-sig", newline="") as stream:
            training = list(csv.DictReader(stream))
        if len(training) != 23113:
            raise ValueError("Training manifest must contain the frozen 23,113 images.")
        for row in training:
            budget.check()
            image_path = safe_image(args.utk_image_root, row["filename"])
            if sha256_file(image_path) != row["sha256"]:
                raise ValueError(f"Training image changed: {row['filename']}")
        metadata = {
            "state": "prepared", "protocol": PROTOCOL, "protocol_sha256": protocol_hash(),
            "input_sha256": INPUT_HASHES, "source_sha256": fingerprints,
            "utk_image_root": str(args.utk_image_root.resolve()),
            "agedb_image_root": str(args.agedb_image_root.resolve()),
            "validation_records": cached,
            "validation_detection_count": sum(row["status"] == "prediction_ready" for row in cached),
            "python": platform.python_version(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        }
        write_json(args.output_root / "study_manifest.json", metadata)
        print(f"Prepared {len(cached)} validation records and verified {len(training)} training files.", flush=True)


def validation_dataset(records: list[dict], image_size: int, tf):
    detected = [row for row in records if row["status"] == "prediction_ready"]
    paths = [row["crop"] for row in detected]

    def load(path):
        pixels = tf.io.decode_png(tf.io.read_file(path), channels=3)
        pixels = tf.image.resize(pixels, (image_size, image_size), antialias=True)
        return tf.keras.applications.mobilenet_v2.preprocess_input(pixels)

    dataset = tf.data.Dataset.from_tensor_slices(paths).map(load, num_parallel_calls=2, deterministic=True)
    return dataset.batch(PROTOCOL["batch_size"]).prefetch(1)


def training_dataset(image_root: Path, image_size: int, epoch_variable, tf):
    """Use stateless transforms keyed by epoch and stable manifest row index."""
    with fixed_paths()["training_manifest"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    paths = [str(safe_image(image_root, row["filename"])) for row in rows]
    ages = [float(row["age"]) for row in rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, ages, np.arange(len(rows), dtype=np.int32)))
    dataset = dataset.shuffle(len(rows), seed=PROTOCOL["seed"], reshuffle_each_iteration=True)

    def load(path, age, index):
        pixels = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        pixels = tf.image.resize(pixels, (image_size, image_size), antialias=True)
        seed = tf.stack([PROTOCOL["seed"] + epoch_variable * 1000, index])
        seeds = tf.random.experimental.stateless_split(seed, 3)
        pixels = tf.image.stateless_random_flip_left_right(pixels, seeds[0])
        pixels = tf.image.stateless_random_brightness(pixels, max_delta=12.0, seed=seeds[1])
        pixels = tf.image.stateless_random_contrast(pixels, 0.9, 1.1, seed=seeds[2])
        return tf.keras.applications.mobilenet_v2.preprocess_input(pixels), tf.cast(age, tf.float32)

    options = tf.data.Options()
    options.deterministic = True
    dataset = dataset.with_options(options).map(load, num_parallel_calls=2, deterministic=True)
    return dataset.batch(PROTOCOL["batch_size"]).prefetch(1)


def predict_validation(model, dataset, records: list[dict], budget) -> tuple[list[dict], dict]:
    from age_intelligence.evaluation.interval_calibration import ordinal_age_distribution, raw_equal_tailed_intervals
    from age_intelligence.evaluation.age_metrics import age_band, classification_metrics, regression_report
    from age_intelligence.inference.age_predictor import age_group_probabilities

    batches = []
    for pixels in dataset:
        budget.check()
        batches.append(np.asarray(model(pixels, training=False), dtype=np.float64))
    logits = np.concatenate(batches)
    detected = [row for row in records if row["status"] == "prediction_ready"]
    if logits.shape != (len(detected), 120):
        raise ValueError("Unexpected ordinal predictions in validation.")
    expected, median, _, _ = raw_equal_tailed_intervals(logits)
    pmf, _ = ordinal_age_distribution(logits)
    predictions = {row["filename"]: dict(row) for row in records}
    for i, row in enumerate(detected):
        probabilities = age_group_probabilities(pmf[i])
        predictions[row["filename"]].update({
            "expected_age": float(expected[i]), "median_age": float(median[i]),
            "age_group": max(probabilities, key=probabilities.get),
        })
    output = list(predictions.values())
    report = regression_report(
        [float(row["age"]) for row in detected], expected.tolist(),
        [row["subject_id"] for row in detected],
    )
    report["pmf_age_group"] = classification_metrics(
        [age_band(float(row["age"])) for row in detected],
        [predictions[row["filename"]]["age_group"] for row in detected],
    )
    return output, report


def train(args: argparse.Namespace, metadata: dict) -> None:
    if args.arm is None:
        raise ValueError("train requires --arm 128 or --arm 160.")
    import tensorflow as tf
    from age_intelligence.models import coral_age  # custom layer registration
    from age_intelligence.models.mobilenet_age import unfreeze_tail
    from scripts.compare_full_image_age_models import read_rows

    tf.config.threading.set_intra_op_parallelism_threads(PROTOCOL["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(PROTOCOL["seed"])
    output = args.output_root / f"arm_{args.arm}"
    output.mkdir(exist_ok=False)
    with ExecutionBudget(args.output_root) as budget:
        reference = tf.keras.models.load_model(fixed_paths()["model"], compile=False)
        model, backbone = transfer_reference(reference, args.arm)
        initial_digest = weight_digest(model)
        del reference
        unfreeze_tail(backbone, PROTOCOL["unfreeze_layer_objects"])
        coral_age.compile_coral_model(model, PROTOCOL["learning_rate"])
        if int(model.optimizer.iterations.numpy()) != 0:
            raise RuntimeError("Both arms require a fresh optimizer.")
        # Reset construction-time randomness before shuffle, augmentation, and dropout.
        tf.keras.utils.set_random_seed(PROTOCOL["seed"])
        epoch_variable = tf.Variable(0, trainable=False, dtype=tf.int32)
        training = training_dataset(Path(metadata["utk_image_root"]), args.arm, epoch_variable, tf)
        records = metadata["validation_records"]
        for row in records:
            if row["status"] == "prediction_ready" and sha256_file(Path(row["crop"])) != row["crop_sha256"]:
                raise ValueError("Lossless validation crop cache changed.")
        validation = validation_dataset(records, args.arm, tf)
        saved_reference = read_rows(fixed_paths()["reference_predictions"])

        class PrimaryValidation(tf.keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.selection = EpochSelection()
                self.records = []

            def on_epoch_begin(self, epoch, logs=None):
                epoch_variable.assign(epoch)

            def on_train_batch_begin(self, batch, logs=None):
                budget.check()

            def evaluate(self, epoch, logs):
                validation_started = time.monotonic()
                rows, report = predict_validation(model, validation, records, budget)
                validate_table(saved_reference, {row["filename"]: row for row in rows})
                score = float(report["subject_macro_mae"])
                logs["val_expected_identity_macro_mae"] = score
                logs["validation_seconds"] = time.monotonic() - validation_started
                improved, stop = self.selection.update(epoch, score)
                if improved:
                    model.save(output / "best_model.keras")
                    write_predictions(output / "best_predictions.csv", rows)
                    write_json(output / "best_metrics.json", report)
                self.records.append({"epoch": epoch, **{k: float(v) for k, v in logs.items()}, "selected": improved})
                write_json(output / "epoch_history.json", self.records)
                print(f"arm={args.arm} epoch={epoch} expected identity MAE={score:.6f} selected={improved}", flush=True)
                if stop:
                    self.model.stop_training = True

            def on_epoch_end(self, epoch, logs=None):
                self.evaluate(epoch + 1, logs if logs is not None else {})

        callback = PrimaryValidation()
        callback.set_model(model)
        callback.evaluate(0, {})
        start = time.monotonic()
        model.fit(training, epochs=PROTOCOL["epochs"], callbacks=[callback], verbose=2)
        optimizer_config = model.optimizer.get_config()
        optimizer_config["learning_rate"] = float(optimizer_config["learning_rate"])
        write_json(output / "run_metadata.json", {
            "state": "completed", "arm": args.arm, "protocol_sha256": protocol_hash(),
            "initial_weight_sha256": initial_digest, "parameter_count": model.count_params(),
            "trainable_tensors": [{"name": w.name, "shape": list(w.shape)} for w in model.trainable_weights],
            "optimizer_initial_iterations": 0,
            "optimizer_config": optimizer_config,
            "optimizer_final_iterations": int(model.optimizer.iterations.numpy()),
            "selected_epoch": callback.selection.best_epoch, "best_identity_macro_mae": callback.selection.best,
            "model_sha256": sha256_file(output / "best_model.keras"),
            "predictions_sha256": sha256_file(output / "best_predictions.csv"),
            "training_seconds": time.monotonic() - start,
            "process_memory_at_completion": process_memory(),
            "tensorflow": tf.__version__, "numpy": np.__version__,
            "devices": [device.name for device in tf.config.list_physical_devices()],
            "calibration_accessed": False, "locked_test_accessed": False,
        })


def compare(args: argparse.Namespace, metadata: dict) -> None:
    from scripts.compare_full_image_age_models import read_rows, compare_runs

    control_dir, candidate_dir = args.output_root / "arm_128", args.output_root / "arm_160"
    first = read_json(control_dir / "run_metadata.json")
    second = read_json(candidate_dir / "run_metadata.json")
    if first["arm"] != 128 or second["arm"] != 160:
        raise ValueError("Control and candidate arm identities do not match the protocol.")
    for directory, record in ((control_dir, first), (candidate_dir, second)):
        if record["state"] != "completed" or record["protocol_sha256"] != protocol_hash():
            raise ValueError("Both arms must finish under the frozen protocol.")
        if sha256_file(directory / "best_model.keras") != record["model_sha256"]:
            raise ValueError("Selected checkpoint changed.")
        if sha256_file(directory / "best_predictions.csv") != record["predictions_sha256"]:
            raise ValueError("Selected prediction file changed.")
    if (first["initial_weight_sha256"] != second["initial_weight_sha256"]
            or first["trainable_tensors"] != second["trainable_tensors"]
            or first["parameter_count"] != second["parameter_count"]):
        raise ValueError("Arms did not begin with equivalent weights and trainable parameters.")
    if (first["optimizer_initial_iterations"] != 0 or second["optimizer_initial_iterations"] != 0
            or first["optimizer_config"] != second["optimizer_config"]):
        raise ValueError("Both arms must use equivalent fresh optimizer configurations.")
    candidate = read_rows(candidate_dir / "best_predictions.csv")
    reference = read_rows(fixed_paths()["reference_predictions"])
    control = read_rows(control_dir / "best_predictions.csv")
    validate_table(reference, candidate)
    validate_table(control, candidate)
    with ExecutionBudget(args.output_root) as budget:
        versus_reference = compare_runs(reference, candidate)
        versus_control = compare_runs(control, candidate)
        # The approved image/band guards apply against the original reference.
        clean_pass = clean_criteria_pass(versus_reference, versus_control)
        summary = {
            "state": "clean_comparison_complete", "protocol": PROTOCOL,
            "versus_original": versus_reference, "versus_control": versus_control,
            "clean_criteria_passed": bool(clean_pass),
            "robustness": {"state": "skipped_clean_criteria_failed"},
            "decision": "reject_keep_seed_43",
        }
        write_json(args.output_root / "comparison.json", summary)
        if clean_pass:
            summary["robustness"] = evaluate_candidate_robustness(args.output_root, metadata, budget)
            if summary["robustness"]["passed"]:
                summary["decision"] = "eligible_for_promotion_and_new_calibration"
        summary["state"] = "completed"
        write_json(args.output_root / "comparison.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


def evaluate_candidate_robustness(root: Path, metadata: dict, budget) -> dict:
    import tensorflow as tf
    from age_intelligence.models import coral_age  # custom layer registration
    from age_intelligence.inference.face_detection import YuNetFaceDetector
    from scripts.evaluate_agedb_robustness import (
        CONDITIONS, choose_validation_images, load_rgb_records, run_condition,
    )

    tf.config.threading.set_intra_op_parallelism_threads(PROTOCOL["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(2)
    selected, _ = choose_validation_images(fixed_paths()["validation"])
    old_selection = read_json(root / "reference_robustness_hashes.json")
    for filename, expected_hash in old_selection.items():
        if sha256_file(ROOT / "artifacts/agedb_robustness" / filename) != expected_hash:
            raise ValueError("Saved robustness reference changed since preparation.")
    load_rgb_records(Path(metadata["agedb_image_root"]), selected)
    frozen_selection = {}
    with (ROOT / "artifacts/agedb_robustness/selection_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        frozen_selection = {row["filename"]: row for row in csv.DictReader(stream)}
    if {row["filename"] for row in selected} != frozen_selection.keys():
        raise ValueError("Robustness identity/image selection changed.")
    for row in selected:
        if row["image_sha256"] != frozen_selection[row["filename"]]["image_sha256"]:
            raise ValueError("Robustness source image changed.")
    detector = YuNetFaceDetector(fixed_paths()["detector"], score_threshold=0.60)
    boxes = {}
    for row in selected:
        budget.check()
        faces = detector.detect(row["rgb"])
        boxes[row["filename"]] = faces[0] if faces else None
    model = tf.keras.models.load_model(root / "arm_160/best_model.keras", compile=False)
    original, candidate = {}, {}
    destination = root / "candidate_robustness"
    destination.mkdir(exist_ok=False)
    for condition in CONDITIONS[1:]:
        budget.check()
        with (ROOT / "artifacts/agedb_robustness" / f"predictions_{condition}.csv").open(encoding="utf-8-sig", newline="") as stream:
            original[condition] = list(csv.DictReader(stream))
        candidate[condition] = run_condition(condition, selected, boxes, detector, model, tf, 64, image_size=160)
        write_predictions(destination / f"predictions_{condition}.csv", candidate[condition])
    return corruption_guard(original, candidate)


def main() -> None:
    args = parse_args()
    fingerprints = check_inputs()
    if args.stage == "prepare":
        from scripts.evaluate_agedb_robustness import CONDITIONS
        prepare(args, fingerprints)
        reference_paths = ["selection_manifest.csv"] + [f"predictions_{condition}.csv" for condition in CONDITIONS[1:]]
        write_json(args.output_root / "reference_robustness_hashes.json", {
            name: sha256_file(ROOT / "artifacts/agedb_robustness" / name) for name in reference_paths
        })
    else:
        metadata = read_json(args.output_root / "study_manifest.json")
        if metadata["protocol_sha256"] != protocol_hash() or metadata["source_sha256"] != fingerprints:
            raise ValueError("Protocol/source code changed after preparation. Inspect before executing.")
        if args.stage == "train":
            train(args, metadata)
        else:
            compare(args, metadata)


if __name__ == "__main__":
    main()
