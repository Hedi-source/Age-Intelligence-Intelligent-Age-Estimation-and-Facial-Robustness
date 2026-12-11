"""Train the MobileNetV2 age baseline on UTKFace and select on AgeDB validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utk-image-root", type=Path, required=True)
    parser.add_argument("--utk-manifest", type=Path, default=PROJECT_ROOT / "work" / "utkface" / "manifest.csv")
    parser.add_argument("--agedb-image-root", type=Path, required=True)
    parser.add_argument("--agedb-manifest", type=Path, default=PROJECT_ROOT / "work" / "agedb" / "manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "mobilenetv2_baseline")
    parser.add_argument("--keras-cache-dir", type=Path, default=None)
    parser.add_argument("--imagenet-weights-path", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--unfreeze-layers", type=int, default=30)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--finetune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-imagenet-weights", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.image_size < 96 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("image-size must be >=96; batch-size and threads must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    keras_cache_dir = args.keras_cache_dir or args.output_dir / "keras_cache"
    keras_cache_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import tensorflow as tf

    from age_intelligence.data.tf_datasets import (
        load_agedb_validation_dataset,
        load_utkface_dataset,
    )
    from age_intelligence.evaluation.age_metrics import regression_report
    from age_intelligence.models.mobilenet_age import (
        build_mobilenet_age_model,
        compile_age_model,
        unfreeze_tail,
    )

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))
    tf.keras.utils.set_random_seed(args.seed)

    train_data, train_count = load_utkface_dataset(
        args.utk_image_root,
        args.utk_manifest,
        args.image_size,
        args.batch_size,
        args.seed,
    )
    validation_data, validation_rows = load_agedb_validation_dataset(
        args.agedb_image_root,
        args.agedb_manifest,
        args.image_size,
        args.batch_size,
    )

    use_imagenet = not args.no_imagenet_weights
    weights: str | None = None
    if use_imagenet:
        weight_file = (
            f"mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_"
            f"{args.image_size}_no_top.h5"
        )
        if args.imagenet_weights_path is not None:
            if not args.imagenet_weights_path.is_file():
                raise FileNotFoundError(args.imagenet_weights_path)
            weights = str(args.imagenet_weights_path.resolve())
        else:
            weights = tf.keras.utils.get_file(
                fname=weight_file,
                origin=(
                    "https://storage.googleapis.com/tensorflow/keras-applications/"
                    f"mobilenet_v2/{weight_file}"
                ),
                cache_dir=str(keras_cache_dir.resolve()),
                cache_subdir="models",
            )
    model, backbone = build_mobilenet_age_model(
        image_size=args.image_size,
        weights=weights,
    )
    best_weights = args.output_dir / "best_model.weights.h5"
    compile_age_model(model, args.head_learning_rate)

    head_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_weights,
            monitor="val_mae",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_mae", mode="min", patience=args.patience,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(args.output_dir / "training_log.csv"), append=False),
    ]
    history_head = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.head_epochs,
        callbacks=head_callbacks,
        verbose=2,
    )
    best_head_mae = float(min(history_head.history["val_mae"]))

    trainable_layers = unfreeze_tail(backbone, args.unfreeze_layers)
    compile_age_model(model, args.finetune_learning_rate)
    finetune_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_weights,
            monitor="val_mae",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            initial_value_threshold=best_head_mae,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_mae", mode="min", patience=args.patience,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(args.output_dir / "training_log.csv"), append=True),
    ]
    history_finetune = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.finetune_epochs,
        callbacks=finetune_callbacks,
        verbose=2,
    )

    model.load_weights(best_weights)
    predictions = np.asarray(model.predict(validation_data, verbose=0)).reshape(-1)
    predictions = np.clip(predictions, 0.0, 120.0)
    true_ages = [float(row["age"]) for row in validation_rows]
    subject_ids = [row["subject_id"] for row in validation_rows]
    report = regression_report(true_ages, predictions.tolist(), subject_ids)
    write_json(args.output_dir / "agedb_validation_metrics.json", report)

    with (args.output_dir / "agedb_validation_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["filename", "subject_id", "true_age", "predicted_age", "absolute_error"],
        )
        writer.writeheader()
        for row, truth, prediction in zip(validation_rows, true_ages, predictions):
            writer.writerow({
                "filename": row["filename"],
                "subject_id": row["subject_id"],
                "true_age": truth,
                "predicted_age": float(prediction),
                "absolute_error": abs(float(prediction) - truth),
            })

    model.save(args.output_dir / "best_model.keras")
    metadata = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "device_names": [device.name for device in tf.config.list_physical_devices()],
        "training_dataset": "UTKFace clean age-only manifest",
        "training_images": train_count,
        "selection_dataset": "AgeDB validation subjects only",
        "validation_images": len(validation_rows),
        "agedb_test_labels_used_for_training_selection_or_metrics": False,
        "utk_manifest_sha256": file_sha256(args.utk_manifest),
        "agedb_manifest_sha256": file_sha256(args.agedb_manifest),
        "imagenet_weights_sha256": file_sha256(Path(weights)) if use_imagenet else None,
        "configuration": {
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "head_epochs_max": args.head_epochs,
            "finetune_epochs_max": args.finetune_epochs,
            "unfreeze_layers": args.unfreeze_layers,
            "head_learning_rate": args.head_learning_rate,
            "finetune_learning_rate": args.finetune_learning_rate,
            "patience": args.patience,
            "threads": args.threads,
            "seed": args.seed,
            "imagenet_weights": use_imagenet,
            "best_head_validation_mae": best_head_mae,
            "head_epochs_ran": len(history_head.epoch),
            "finetune_epochs_ran": len(history_finetune.epoch),
            "finetune_trainable_backbone_layers": trainable_layers,
        },
        "validation_metrics": report,
    }
    write_json(args.output_dir / "run_metadata.json", metadata)
    print(json.dumps(metadata, indent=2, allow_nan=False))
    print(f"Local artifacts written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
