"""Create a fixed, identity-disjoint AgeDB calibration/final-test selection.

Selection is derived only from subject IDs, filenames, hashes, and the existing
AgeDB split label. Age labels, image quality, and model predictions are not
used to assign subjects or choose one image per subject.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agedb-manifest", type=Path,
        default=PROJECT_ROOT / "work" / "agedb" / "manifest.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "work" / "agedb_calibration",
    )
    parser.add_argument("--calibration-subjects", type=int, default=90)
    parser.add_argument("--selection-seed", type=str, default="2026")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(seed: str, purpose: str, *parts: str) -> str:
    payload = "|".join((seed, purpose, *parts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.calibration_subjects < 1:
        raise ValueError("--calibration-subjects must be positive.")
    if not args.agedb_manifest.is_file():
        raise FileNotFoundError(args.agedb_manifest)

    with args.agedb_manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "subject_id", "sha256", "split"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"AgeDB manifest must contain columns: {sorted(required)}")
        selection_rows = [
            {
                "filename": row["filename"],
                "subject_id": row["subject_id"],
                "sha256": row["sha256"],
                "split": row["split"],
            }
            for row in reader
        ]

    # Selection keys deliberately never include or inspect the age column.
    original_test_rows = [row for row in selection_rows if row["split"] == "test"]
    if not original_test_rows:
        raise ValueError("No rows with split='test' were found in the AgeDB manifest.")
    by_subject: dict[str, list[dict[str, str]]] = {}
    for row in original_test_rows:
        subject_id = row["subject_id"].strip()
        filename = row["filename"].strip()
        image_hash = row["sha256"].strip()
        if not subject_id or not filename or not image_hash:
            raise ValueError("AgeDB test manifest contains a missing required value.")
        by_subject.setdefault(subject_id, []).append(row)

    subject_ids = sorted(by_subject)
    if args.calibration_subjects >= len(subject_ids):
        raise ValueError(
            f"Need at least one locked-test subject; requested {args.calibration_subjects} "
            f"from {len(subject_ids)} subjects."
        )

    calibration_ids = set(
        sorted(subject_ids, key=lambda sid: stable_key(args.selection_seed, "subject", sid))[
            : args.calibration_subjects
        ]
    )

    calibration_rows: list[dict[str, str]] = []
    locked_test_rows: list[dict[str, str]] = []
    locked_test_all_rows: list[dict[str, str]] = []
    selected_calibration: dict[str, dict[str, str]] = {}
    for subject_id in subject_ids:
        candidate_rows = by_subject[subject_id]
        selected = min(
            candidate_rows,
            key=lambda row: stable_key(
                args.selection_seed, "image", subject_id, row["filename"].strip()
            ),
        )
        base = {
            "subject_id": subject_id,
            "filename": selected["filename"].strip(),
            "sha256": selected["sha256"].strip(),
        }
        if subject_id in calibration_ids:
            selected_calibration[base["filename"]] = base
        else:
            # The locked-test selection intentionally contains no age labels.
            locked_test_rows.append(base)
            locked_test_all_rows.extend(
                {
                    "subject_id": subject_id,
                    "filename": row["filename"].strip(),
                    "sha256": row["sha256"].strip(),
                }
                for row in candidate_rows
            )

    # Read the age field only for the already-frozen calibration filenames.
    with args.agedb_manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            filename = row["filename"].strip()
            if filename not in selected_calibration:
                continue
            if row["split"] != "test" or row["subject_id"].strip() not in calibration_ids:
                raise RuntimeError("Selected calibration record changed identity or split.")
            age_text = row.get("age", "").strip()
            if not age_text:
                raise ValueError(f"Missing calibration age label for {filename}")
            age = float(age_text)
            if not 0.0 <= age <= 120.0:
                raise ValueError(f"Calibration age outside model support: {age}")
            calibration_rows.append({**selected_calibration[filename], "age": str(int(age))})

    if len(calibration_rows) != len(selected_calibration):
        raise RuntimeError("Could not retrieve every selected calibration age label.")

    calibration_rows.sort(key=lambda row: row["subject_id"])
    locked_test_rows.sort(key=lambda row: row["subject_id"])
    locked_test_all_rows.sort(key=lambda row: (row["subject_id"], row["filename"]))
    if len(calibration_rows) != args.calibration_subjects:
        raise RuntimeError("Unexpected calibration subject count.")
    if set(row["subject_id"] for row in calibration_rows) & set(
        row["subject_id"] for row in locked_test_rows
    ):
        raise RuntimeError("Subject leakage detected between calibration and locked test.")
    selected_hashes = [row["sha256"] for row in calibration_rows + locked_test_rows]
    if len(selected_hashes) != len(set(selected_hashes)):
        raise RuntimeError("An exact duplicate image appears in the selected records.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = args.output_dir / "calibration_manifest.csv"
    locked_path = args.output_dir / "locked_test_selection.csv"
    locked_all_path = args.output_dir / "locked_test_all_images.csv"
    write_csv(
        calibration_path,
        calibration_rows,
        ["subject_id", "filename", "sha256", "age"],
    )
    write_csv(
        locked_path,
        locked_test_rows,
        ["subject_id", "filename", "sha256"],
    )
    write_csv(
        locked_all_path,
        locked_test_all_rows,
        ["subject_id", "filename", "sha256"],
    )

    metadata = {
        "selection_seed": args.selection_seed,
        "selection_algorithm": "SHA-256 keyed ranking by seed, purpose, subject ID, and filename",
        "image_selection_rule": "one hash-ranked image per subject; age, quality, and model output excluded",
        "input_manifest_sha256": sha256_file(args.agedb_manifest),
        "calibration_manifest_sha256": sha256_file(calibration_path),
        "locked_test_selection_sha256": sha256_file(locked_path),
        "locked_test_all_images_sha256": sha256_file(locked_all_path),
        "original_test_subjects": len(subject_ids),
        "calibration_subjects": len(calibration_rows),
        "locked_test_subjects": len(locked_test_rows),
        "locked_test_all_image_count": len(locked_test_all_rows),
        "test_age_labels_written": False,
        "age_labels_used_for_selection": False,
        "validation_used_for_model_selection": True,
        "model_selection_split_remains_untouched_by_this_script": True,
    }
    (args.output_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, allow_nan=False))
    print(f"Calibration manifest: {calibration_path.resolve()}")
    print(f"Locked-test selection (labels omitted): {locked_path.resolve()}")
    print(f"Locked-test all-image list (labels omitted): {locked_all_path.resolve()}")


if __name__ == "__main__":
    main()
