"""Train a CORAL-style ordinal age model using the approved identity-aware split."""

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
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "coral_mobilenetv2_128")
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
    parser.add_argument(
        "--age-bin-weight-power", type=float, default=0.0,
        help=("Optional inverse-frequency sample weighting across age bands; "
              "0 disables weighting, 0.5 is a mild square-root correction."),
    )
    parser.add_argument("--no-imagenet-weights", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import tensorflow as tf

    from age_intelligence.data.tf_datasets import (
        load_agedb_validation_dataset,
        load_utkface_dataset,
    )
    from age_intelligence.evaluation.age_metrics import regression_report
    from age_intelligence.evaluation.ordinal_metrics import decode_ordinal_logits
    from age_intelligence.models.coral_age import (
        build_coral_age_model,
        compile_coral_model,
    )
    from age_intelligence.models.mobilenet_age import unfreeze_tail

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))
    tf.keras.utils.set_random_seed(args.seed)
    train_data, train_count = load_utkface_dataset(
        args.utk_image_root, args.utk_manifest, args.image_size, args.batch_size,
        args.seed, age_bin_weight_power=args.age_bin_weight_power,
    )
    validation_data, validation_rows = load_agedb_validation_dataset(
        args.agedb_image_root, args.agedb_manifest, args.image_size, args.batch_size
    )

    use_imagenet = not args.no_imagenet_weights
    weights: str | None = None
    if use_imagenet:
        weight_file = (
            "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_"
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
                cache_dir=str((args.output_dir / "keras_cache").resolve()),
                cache_subdir="models",
            )

    model, backbone = build_coral_age_model(
        image_size=args.image_size,
        weights=weights,
    )
    best_weights = args.output_dir / "best_model.weights.h5"
    compile_coral_model(model, args.head_learning_rate)
    log_path = args.output_dir / "training_log.csv"
    head_history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.head_epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                best_weights, monitor="val_expected_mae", mode="min", save_best_only=True,
                save_weights_only=True, verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_expected_mae", mode="min", patience=args.patience,
                restore_best_weights=True, verbose=1,
            ),
            tf.keras.callbacks.CSVLogger(str(log_path), append=False),
        ],
        verbose=2,
    )
    best_head_expected_mae = float(min(head_history.history["val_expected_mae"]))

    trainable_layers = unfreeze_tail(backbone, args.unfreeze_layers)
    compile_coral_model(model, args.finetune_learning_rate)
    fine_history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.finetune_epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                best_weights, monitor="val_expected_mae", mode="min", save_best_only=True,
                save_weights_only=True, initial_value_threshold=best_head_expected_mae, verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_expected_mae", mode="min", patience=args.patience,
                restore_best_weights=True, verbose=1,
            ),
            tf.keras.callbacks.CSVLogger(str(log_path), append=True),
        ],
        verbose=2,
    )

    model.load_weights(best_weights)
    logits = np.asarray(model.predict(validation_data, verbose=0))
    true_ages = [float(row["age"]) for row in validation_rows]
    subject_ids = [row["subject_id"] for row in validation_rows]
    decoded = decode_ordinal_logits(logits, true_ages)
    median_report = regression_report(true_ages, decoded["median_age"].tolist(), subject_ids)
    expected_report = regression_report(true_ages, decoded["expected_age"].tolist(), subject_ids)
    results = {
        "primary_decode": "CORAL expected age (sum of P(age > k)); selected by validation expected-age MAE",
        "secondary_decode": "ordinal median (count of thresholds with P(age > k) > 0.5)",
        "median_age_metrics": median_report,
        "expected_age_metrics": expected_report,
        "ordinal_distribution": {
            "threshold_brier_score": decoded["threshold_brier_score"],
            "monotonicity_violations": decoded["monotonicity_violations"],
            "raw_90pct_interval_coverage": decoded["nominal_interval_coverage"],
            "raw_90pct_interval_mean_width_years": decoded["mean_interval_width"],
        },
    }
    (args.output_dir / "agedb_validation_metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (args.output_dir / "agedb_validation_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "filename", "subject_id", "true_age", "median_age", "expected_age",
                "raw_90pct_lower", "raw_90pct_upper",
            ],
        )
        writer.writeheader()
        for index, row in enumerate(validation_rows):
            writer.writerow({
                "filename": row["filename"],
                "subject_id": row["subject_id"],
                "true_age": true_ages[index],
                "median_age": float(decoded["median_age"][index]),
                "expected_age": float(decoded["expected_age"][index]),
                "raw_90pct_lower": float(decoded["raw_lower_quantile"][index]),
                "raw_90pct_upper": float(decoded["raw_upper_quantile"][index]),
            })

    model.save(args.output_dir / "best_model.keras")
    metadata = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "devices": [device.name for device in tf.config.list_physical_devices()],
        "training_images": train_count,
        "validation_images": len(validation_rows),
        "validation_identities": len(set(subject_ids)),
        "agedb_test_labels_used_for_training_selection_or_metrics": False,
        "utk_manifest_sha256": sha256(args.utk_manifest),
        "agedb_manifest_sha256": sha256(args.agedb_manifest),
        "imagenet_weights_sha256": sha256(Path(weights)) if use_imagenet else None,
        "config": {
            "model": "MobileNetV2 plus 120 threshold CORAL-style ordinal head",
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "epochs_head": len(head_history.epoch),
            "epochs_finetune": len(fine_history.epoch),
            "seed": args.seed,
            "patience": args.patience,
            "head_learning_rate": args.head_learning_rate,
            "finetune_learning_rate": args.finetune_learning_rate,
            "finetune_trainable_backbone_layers": trainable_layers,
            "best_head_expected_mae": best_head_expected_mae,
            "imagenet_weights": use_imagenet,
            "age_bin_weight_power": args.age_bin_weight_power,
        },
        "validation_metrics": results,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, allow_nan=False))
    print(f"Local artifacts written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
