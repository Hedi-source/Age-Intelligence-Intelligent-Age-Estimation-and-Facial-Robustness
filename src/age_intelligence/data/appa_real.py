"""APPA-REAL metadata validation and local evaluation-manifest creation."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError


SPLITS = ("train", "valid", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_image(
    path: Path,
) -> tuple[tuple[int, int] | None, str | None, str | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            dimensions = image.size
        return dimensions, _sha256(path), None
    except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as exc:
        return None, None, f"image cannot be decoded: {type(exc).__name__}"


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _as_float(value: str, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} is not numeric") from exc
    if not 0 <= number <= 120:
        raise ValueError(f"{field} is outside the expected 0..120 age range")
    return number


def build_appa_manifest(
    dataset_root: Path,
    output_dir: Path,
    workers: int = 8,
) -> dict[str, object]:
    """Validate APPA-REAL official CSV splits and create a local manifest.

    The manifest includes both original images and official face crops. It uses
    real age as the primary target and preserves apparent-age mean/std and rating
    count as separate fields. The dataset does not provide a subject ID here.
    """
    root = dataset_root.expanduser().resolve()
    destination = output_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"APPA-REAL directory does not exist: {root}")
    if destination == root or root in destination.parents:
        raise ValueError("Output directory must be outside the source APPA-REAL directory")
    if workers < 1:
        raise ValueError("workers must be at least 1")

    manifest: list[dict[str, object]] = []
    issues: list[dict[str, str]] = []
    split_summaries: dict[str, dict[str, object]] = {}
    original_hashes: dict[str, list[str]] = defaultdict(list)
    crop_hashes: dict[str, list[str]] = defaultdict(list)

    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected APPA-REAL split directory is missing: {split_dir}")

        average_rows = _read_rows(root / f"gt_avg_{split}.csv")
        vote_rows = _read_rows(root / f"gt_{split}.csv")
        vote_counts: Counter[str] = Counter()
        vote_real_ages: dict[str, set[float]] = defaultdict(set)
        vote_apparent_ages: dict[str, list[float]] = defaultdict(list)
        for vote in vote_rows:
            filename = vote.get("file_name", "")
            vote_counts[filename] += 1
            try:
                vote_real_ages[filename].add(_as_float(vote.get("real_age", ""), "vote real_age"))
                vote_apparent_ages[filename].append(
                    _as_float(vote.get("apparent_age", ""), "vote apparent_age")
                )
            except ValueError as exc:
                issues.append({"split": split, "file_name": filename, "reason": str(exc)})

        split_records: list[dict[str, object]] = []
        seen_names: set[str] = set()
        for row in average_rows:
            filename = row.get("file_name", "")
            if not filename or filename in seen_names:
                issues.append({"split": split, "file_name": filename, "reason": "empty or duplicate filename in average-label CSV"})
                continue
            seen_names.add(filename)

            original = split_dir / filename
            face_crop = split_dir / f"{filename}_face.jpg"
            if not original.is_file() or not face_crop.is_file():
                missing = []
                if not original.is_file():
                    missing.append("original image")
                if not face_crop.is_file():
                    missing.append("face crop")
                issues.append({"split": split, "file_name": filename, "reason": "missing " + " and ".join(missing)})
                continue

            try:
                real_age = _as_float(row.get("real_age", ""), "real_age")
                apparent_mean = _as_float(row.get("apparent_age_avg", ""), "apparent_age_avg")
                apparent_std = float(row.get("apparent_age_std", ""))
                number_of_ratings = int(row.get("num_ratings", ""))
                if apparent_std < 0 or number_of_ratings < 1:
                    raise ValueError("apparent_age_std must be nonnegative and num_ratings must be positive")
            except ValueError as exc:
                issues.append({"split": split, "file_name": filename, "reason": str(exc)})
                continue

            vote_real_ages_for_image = vote_real_ages.get(filename, set())
            if vote_real_ages_for_image != {real_age}:
                issues.append({"split": split, "file_name": filename, "reason": "real age differs between summary and rating rows"})
                continue
            if vote_counts[filename] != number_of_ratings:
                issues.append({"split": split, "file_name": filename, "reason": "num_ratings differs from count of individual ratings"})
                continue
            apparent_votes = vote_apparent_ages.get(filename, [])
            if not apparent_votes:
                issues.append({"split": split, "file_name": filename, "reason": "no apparent-age vote rows found"})
                continue
            vote_mean = statistics.mean(apparent_votes)
            vote_std = statistics.stdev(apparent_votes) if len(apparent_votes) > 1 else 0.0
            if abs(vote_mean - apparent_mean) > 1e-6 or abs(vote_std - apparent_std) > 1e-6:
                issues.append({"split": split, "file_name": filename, "reason": "apparent-age summary differs from individual rating rows"})
                continue

            original_dims, original_sha, original_error = _inspect_image(original)
            crop_dims, crop_sha, crop_error = _inspect_image(face_crop)
            if original_error or crop_error:
                issues.append({
                    "split": split,
                    "file_name": filename,
                    "reason": "; ".join(error for error in (original_error, crop_error) if error),
                })
                continue

            record = {
                "split": split,
                "file_name": filename,
                "face_crop_file_name": face_crop.name,
                "real_age": real_age,
                "apparent_age_mean": apparent_mean,
                "apparent_age_std": apparent_std,
                "num_ratings": number_of_ratings,
                "original_sha256": original_sha,
                "face_crop_sha256": crop_sha,
                "original_width": original_dims[0],
                "original_height": original_dims[1],
                "face_crop_width": crop_dims[0],
                "face_crop_height": crop_dims[1],
                "subject_id_available": False,
            }
            split_records.append(record)
            original_hashes[original_sha].append(split)
            crop_hashes[crop_sha].append(split)

        ages = [float(record["real_age"]) for record in split_records]
        split_summaries[split] = {
            "official_average_label_rows": len(average_rows),
            "individual_rating_rows": len(vote_rows),
            "images_with_valid_original_and_crop": len(split_records),
            "mean_ratings_per_image": round(statistics.mean(record["num_ratings"] for record in split_records), 3) if split_records else None,
            "real_age_min": min(ages) if ages else None,
            "real_age_max": max(ages) if ages else None,
            "real_age_mean": round(statistics.mean(ages), 3) if ages else None,
            "real_age_median": statistics.median(ages) if ages else None,
            "apparent_age_mean": round(statistics.mean(record["apparent_age_mean"] for record in split_records), 3) if split_records else None,
            "apparent_age_std_mean": round(statistics.mean(record["apparent_age_std"] for record in split_records), 3) if split_records else None,
        }
        manifest.extend(split_records)

    destination.mkdir(parents=True, exist_ok=True)
    fields = [
        "split", "file_name", "face_crop_file_name", "real_age", "apparent_age_mean",
        "apparent_age_std", "num_ratings", "original_sha256", "face_crop_sha256",
        "original_width", "original_height", "face_crop_width", "face_crop_height",
        "subject_id_available",
    ]
    _write_csv(destination / "manifest.csv", manifest, fields)
    _write_csv(destination / "issues.csv", issues, ["split", "file_name", "reason"])

    duplicate_hashes = lambda mapping: sum(len(splits) > 1 for splits in mapping.values())
    cross_split_duplicate_hashes = lambda mapping: sum(len(set(splits)) > 1 for splits in mapping.values())
    summary: dict[str, object] = {
        "split_summaries": split_summaries,
        "manifest_rows": len(manifest),
        "issues": len(issues),
        "unique_original_hashes": len(original_hashes),
        "original_duplicate_hash_groups": duplicate_hashes(original_hashes),
        "original_cross_split_duplicate_hash_groups": cross_split_duplicate_hashes(original_hashes),
        "unique_face_crop_hashes": len(crop_hashes),
        "face_crop_duplicate_hash_groups": duplicate_hashes(crop_hashes),
        "face_crop_cross_split_duplicate_hash_groups": cross_split_duplicate_hashes(crop_hashes),
        "subject_identity_metadata_available": False,
    }
    (destination / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
