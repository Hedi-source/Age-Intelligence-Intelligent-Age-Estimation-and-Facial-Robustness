"""AgeDB metadata parsing and identity-disjoint validation/test split creation."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class AgeDBRecord:
    """Age-only metadata parsed from one official AgeDB image filename."""

    filename: str
    image_id: int
    subject_id: str
    age: int
    sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class AgeDBIssue:
    filename: str
    reason: str


def _parse_filename(path: Path) -> tuple[int, str, int] | None:
    """Parse ``image_id_subject_name_age_gender.jpg`` without assuming a name length."""
    fields = path.stem.split("_")
    if (
        len(fields) < 4
        or not fields[0].isdigit()
        or not fields[-2].isdigit()
        or fields[-1].casefold() not in {"f", "m"}
    ):
        return None

    image_id = int(fields[0])
    age = int(fields[-2])
    if not 0 <= age <= 120:
        return None

    raw_subject = "_".join(fields[1:-2]).strip()
    if not raw_subject:
        return None
    subject_id = unicodedata.normalize("NFC", raw_subject).casefold()
    return image_id, subject_id, age


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_one(path: Path, root: Path) -> tuple[AgeDBRecord | None, AgeDBIssue | None]:
    parsed = _parse_filename(path)
    if parsed is None:
        return None, AgeDBIssue(path.name, "filename does not contain valid image_id, subject, age, gender fields")

    image_id, subject_id, age = parsed
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
    except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as exc:
        return None, AgeDBIssue(path.name, f"image cannot be decoded: {type(exc).__name__}")

    return AgeDBRecord(
        filename=path.relative_to(root).as_posix(),
        image_id=image_id,
        subject_id=subject_id,
        age=age,
        sha256=_sha256(path),
        width=width,
        height=height,
    ), None


def _write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _assign_identity_splits(
    records: list[AgeDBRecord],
    validation_fraction: float,
    seed: int,
    n_strata: int = 5,
) -> dict[str, str]:
    """Stratify subjects approximately by median age, then split whole subjects."""
    subject_ages: dict[str, list[int]] = defaultdict(list)
    for record in records:
        subject_ages[record.subject_id].append(record.age)

    ordered = sorted(
        ((subject_id, statistics.median(ages)) for subject_id, ages in subject_ages.items()),
        key=lambda item: (item[1], item[0]),
    )
    buckets: dict[int, list[str]] = defaultdict(list)
    for rank, (subject_id, _median_age) in enumerate(ordered):
        bucket = min(n_strata - 1, rank * n_strata // len(ordered))
        buckets[bucket].append(subject_id)

    assignment: dict[str, str] = {}
    for bucket, subject_ids in sorted(buckets.items()):
        shuffled = list(subject_ids)
        random.Random(seed + bucket).shuffle(shuffled)
        n_validation = round(len(shuffled) * validation_fraction)
        if len(shuffled) > 1:
            n_validation = min(len(shuffled) - 1, max(1, n_validation))
        else:
            n_validation = 0
        for subject_id in shuffled[:n_validation]:
            assignment[subject_id] = "validation"
        for subject_id in shuffled[n_validation:]:
            assignment[subject_id] = "test"
    return assignment


def build_agedb_manifest_and_split(
    images_root: Path,
    output_dir: Path,
    workers: int = 8,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, object]:
    """Build local AgeDB manifests and a subject-disjoint validation/test split.

    The dataset is evaluation-only in the current project plan. All AgeDB subjects
    are assigned to either validation/calibration or final test; no AgeDB image is
    assigned to model training. Exact duplicate groups with conflicting age or
    subject metadata are quarantined. Images remain at their original paths.
    """
    root = images_root.expanduser().resolve()
    destination = output_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"AgeDB images directory does not exist: {root}")
    if destination == root or root in destination.parents:
        raise ValueError("Output directory must be outside the source images directory")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg"}
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        inspected = list(executor.map(lambda path: _inspect_one(path, root), paths))

    records = [record for record, issue in inspected if record is not None]
    issues = [asdict(issue) for record, issue in inspected if issue is not None]
    by_hash: dict[str, list[AgeDBRecord]] = defaultdict(list)
    for record in records:
        by_hash[record.sha256].append(record)

    clean_records: list[AgeDBRecord] = []
    quarantine: list[dict[str, object]] = []
    duplicate_groups = 0
    duplicate_extra_files = 0
    conflicting_age_groups = 0
    conflicting_subject_groups = 0
    for digest, group in sorted(by_hash.items()):
        group = sorted(group, key=lambda record: record.filename)
        if len(group) > 1:
            duplicate_groups += 1
            duplicate_extra_files += len(group) - 1
        reasons: list[str] = []
        if len({record.age for record in group}) > 1:
            conflicting_age_groups += 1
            reasons.append("exact duplicate has conflicting age labels")
        if len({record.subject_id for record in group}) > 1:
            conflicting_subject_groups += 1
            reasons.append("exact duplicate has conflicting subject labels")
        if reasons:
            reason = "; ".join(reasons)
            quarantine.extend(
                {**asdict(record), "group_sha256": digest, "reason": reason}
                for record in group
            )
            continue
        clean_records.append(group[0])

    split_by_subject = _assign_identity_splits(clean_records, validation_fraction, seed)
    assigned = [
        {**asdict(record), "split": split_by_subject[record.subject_id]}
        for record in clean_records
    ]

    validation_subjects = {
        subject_id for subject_id, split in split_by_subject.items() if split == "validation"
    }
    test_subjects = {
        subject_id for subject_id, split in split_by_subject.items() if split == "test"
    }
    if validation_subjects & test_subjects:
        raise RuntimeError("Identity overlap detected between validation and test")

    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(
        destination / "manifest.csv",
        assigned,
        [*AgeDBRecord.__dataclass_fields__, "split"],
    )
    _write_csv(
        destination / "quarantine_conflicts.csv",
        quarantine,
        [*AgeDBRecord.__dataclass_fields__, "group_sha256", "reason"],
    )
    _write_csv(destination / "issues.csv", issues, ["filename", "reason"])

    split_summary: dict[str, dict[str, object]] = {}
    for split in ("validation", "test"):
        split_records = [row for row in assigned if row["split"] == split]
        split_ages = [int(row["age"]) for row in split_records]
        split_summary[split] = {
            "images": len(split_records),
            "subjects": len({str(row["subject_id"]) for row in split_records}),
            "mean_age": round(statistics.mean(split_ages), 3) if split_ages else None,
            "median_age": statistics.median(split_ages) if split_ages else None,
        }

    summary: dict[str, object] = {
        "files_scanned": len(paths),
        "readable_age_labeled_images": len(records),
        "files_with_issues": len(issues),
        "distinct_image_hashes": len(by_hash),
        "exact_duplicate_groups": duplicate_groups,
        "extra_exact_duplicate_files": duplicate_extra_files,
        "conflicting_age_duplicate_groups": conflicting_age_groups,
        "conflicting_subject_duplicate_groups": conflicting_subject_groups,
        "quarantined_files": len(quarantine),
        "clean_manifest_rows": len(assigned),
        "unique_subjects": len(split_by_subject),
        "validation_fraction_requested": validation_fraction,
        "validation_subjects": len(validation_subjects),
        "test_subjects": len(test_subjects),
        "identity_overlap_validation_test": len(validation_subjects & test_subjects),
        "seed": seed,
        "splits": split_summary,
    }
    (destination / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
