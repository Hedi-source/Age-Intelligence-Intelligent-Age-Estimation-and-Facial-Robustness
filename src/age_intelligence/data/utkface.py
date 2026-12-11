"""Age-only UTKFace manifest creation with exact-duplicate handling."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class ImageRecord:
    """Metadata for one readable, age-labeled image."""

    filename: str
    age: int
    sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class FileIssue:
    """A file that cannot be used by the age-only manifest."""

    filename: str
    reason: str


def _age_from_filename(path: Path) -> int:
    """Parse only the age field, which is the first underscore-delimited token."""
    first_field = path.name.split("_", maxsplit=1)[0]
    try:
        age = int(first_field)
    except ValueError as exc:
        raise ValueError("age field is not an integer") from exc
    if not 0 <= age <= 116:
        raise ValueError(f"age {age} is outside the expected 0..116 range")
    return age


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_one(path: Path, root: Path) -> tuple[ImageRecord | None, FileIssue | None]:
    try:
        age = _age_from_filename(path)
    except ValueError as exc:
        return None, FileIssue(path.name, str(exc))

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
    except (OSError, UnidentifiedImageError) as exc:
        return None, FileIssue(path.name, f"image cannot be decoded: {type(exc).__name__}")

    record = ImageRecord(
        filename=path.relative_to(root).as_posix(),
        age=age,
        sha256=_sha256(path),
        width=width,
        height=height,
    )
    return record, None


def _write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_utkface_manifest(
    dataset_root: Path,
    output_dir: Path,
    workers: int = 8,
) -> dict[str, int | bool]:
    """Create local manifests without changing or copying source images.

    Exact duplicate groups with a single age are collapsed to one canonical file.
    Groups with conflicting age labels are written to a quarantine CSV and omitted
    from the clean manifest. Output inside the source dataset is rejected.
    """
    root = dataset_root.expanduser().resolve()
    destination = output_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if destination == root or root in destination.parents:
        raise ValueError("Output directory must be outside the source dataset directory")
    if workers < 1:
        raise ValueError("workers must be at least 1")

    paths = sorted(
        path for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        inspected = list(executor.map(lambda path: _inspect_one(path, root), paths))

    records = [record for record, issue in inspected if record is not None]
    issues = [asdict(issue) for record, issue in inspected if issue is not None]
    by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_hash[record.sha256].append(record)

    clean_records: list[ImageRecord] = []
    quarantine_rows: list[dict[str, object]] = []
    duplicate_groups = 0
    duplicate_extra_files = 0
    conflicting_age_groups = 0
    conflicting_age_files = 0

    for digest, group in sorted(by_hash.items()):
        group = sorted(group, key=lambda record: record.filename)
        if len(group) > 1:
            duplicate_groups += 1
            duplicate_extra_files += len(group) - 1
        ages = {record.age for record in group}
        if len(ages) > 1:
            conflicting_age_groups += 1
            conflicting_age_files += len(group)
            quarantine_rows.extend(
                {**asdict(record), "group_sha256": digest, "reason": "exact duplicate has conflicting age labels"}
                for record in group
            )
            continue
        clean_records.append(group[0])

    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(
        destination / "manifest.csv",
        (asdict(record) for record in clean_records),
        list(ImageRecord.__dataclass_fields__),
    )
    _write_csv(
        destination / "quarantine_conflicting_age_duplicates.csv",
        quarantine_rows,
        [*ImageRecord.__dataclass_fields__, "group_sha256", "reason"],
    )
    _write_csv(destination / "issues.csv", issues, ["filename", "reason"])

    summary = {
        "files_scanned": len(paths),
        "readable_age_labeled_images": len(records),
        "files_with_issues": len(issues),
        "distinct_image_hashes": len(by_hash),
        "exact_duplicate_groups": duplicate_groups,
        "extra_exact_duplicate_files": duplicate_extra_files,
        "conflicting_age_duplicate_groups": conflicting_age_groups,
        "files_in_conflicting_age_groups": conflicting_age_files,
        "clean_manifest_rows": len(clean_records),
        "identity_disjointness_established": False,
    }
    (destination / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
