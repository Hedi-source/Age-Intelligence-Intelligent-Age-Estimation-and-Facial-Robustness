"""Shared, frozen protocol and lightweight utilities for the resolution study."""

from __future__ import annotations

import csv
import hashlib
import json
import time
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROTOCOL = {
    "version": "resolution-study-v1",
    "sizes": [128, 160],
    "seed": 43,
    "epochs": 3,
    "patience": 1,
    "batch_size": 64,
    "learning_rate": 5e-6,
    "unfreeze_layer_objects": 30,
    "threads": 4,
    "budget_seconds": 90 * 60,
    "epoch_zero_is_selectable": True,
    "primary_metric": "full_image_expected_age_identity_macro_mae",
    "bootstrap_replicates": 5000,
    "bootstrap_seed": 2026,
    "minimum_gain_years": 0.25,
    "maximum_image_mae_increase_years": 0.25,
    "maximum_supported_band_mae_increase_years": 1.0,
    "band_minimum_images": 50,
    "band_minimum_identities": 30,
    "maximum_mean_corruption_mae_increase_years": 1.0,
    "maximum_single_corruption_mae_increase_years": 2.0,
    "detector_score_threshold": 0.60,
    "crop_margin_ratio": 0.0,
}
INPUT_HASHES = {
    "model": "138568fcb42cd1b5be8dc53fc8fb7fad32c903bcd54fffbaea507aa8f6ac0f29",
    "detector": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "validation": "c5286079b57d10181d0d95603f677a7dd8b1bb80ca5f4ddf958f9c1a5934f16e",
    "reference_predictions": "8d61a9a99fc35480f3ad688b2b5d5fe79b9652cd0afabd59ce29d0d2c18f9dfd",
    "training_manifest": "8cc01977796d0a1e2c57d1f2ed03d8c272bba13b0076c7b29f585e9531d684e3",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol_hash() -> str:
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_predictions(path: Path, rows: list[dict]) -> None:
    fields = ["filename", "subject_id", "age", "status", "expected_age", "median_age", "age_group"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def process_memory() -> dict[str, int | None]:
    """Windows process working set, without adding a monitoring dependency."""
    if os.name != "nt":
        return {"working_set_bytes": None, "peak_working_set_bytes": None}
    import ctypes
    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    if not get_memory(handle(), ctypes.byref(counters), counters.cb):
        raise OSError("Cannot read process memory counters.")
    return {"working_set_bytes": int(counters.WorkingSetSize),
            "peak_working_set_bytes": int(counters.PeakWorkingSetSize)}


def weight_digest(model) -> str:
    digest = hashlib.sha256()
    for array in model.get_weights():
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def transfer_reference(reference, image_size: int):
    """Copy every weight, including BN state and ordered-threshold parameters."""
    from age_intelligence.models.coral_age import build_coral_age_model

    if image_size not in PROTOCOL["sizes"]:
        raise ValueError("The frozen study supports only 128 and 160 pixels.")
    model, backbone = build_coral_age_model(image_size=image_size, weights=None)
    source_weights, target_weights = reference.get_weights(), model.get_weights()
    if len(source_weights) != len(target_weights):
        raise ValueError("Architecture has a different number of weight tensors.")
    for source, target in zip(source_weights, target_weights):
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError("Transferred weight shape or dtype mismatch.")
    if model.count_params() != reference.count_params():
        raise ValueError("Parameter count changed with input resolution.")
    model.set_weights(source_weights)
    if weight_digest(model) != weight_digest(reference):
        raise ValueError("Weight values differ after transfer.")
    return model, backbone


def validate_table(reference: dict, candidate: dict) -> None:
    if reference.keys() != candidate.keys():
        raise ValueError("Prediction tables must have identical filenames.")
    for filename, original in reference.items():
        row = candidate[filename]
        if row["subject_id"] != original["subject_id"] or float(row["age"]) != float(original["age"]):
            raise ValueError("Identity or label differs in paired prediction tables.")
        if row["status"] != original["status"]:
            raise ValueError("Detection statuses differ with an unchanged detector.")
        if row["status"] == "prediction_ready":
            values = [float(row[key]) for key in ("expected_age", "median_age")]
            if not np.isfinite(values).all() or any(value < 0 or value > 120 for value in values):
                raise ValueError("Age predictions must be finite and within model support.")


def corruption_guard(reference: dict[str, list[dict]], candidate: dict[str, list[dict]]) -> dict:
    from scripts.evaluate_agedb_robustness import CONDITIONS

    conditions = list(CONDITIONS[1:])
    if set(reference) != set(conditions) or set(candidate) != set(conditions):
        raise ValueError("All nine frozen corruption conditions are required.")
    results = {}
    for condition in conditions:
        first = {row["filename"]: row for row in reference[condition]}
        second = {row["filename"]: row for row in candidate[condition]}
        if len(first) != len(reference[condition]) or len(second) != len(candidate[condition]):
            raise ValueError("Duplicate filenames in corruption predictions.")
        if len(first) != 115 or len({row["subject_id"] for row in first.values()}) != 115:
            raise ValueError("Each corruption requires exactly the fixed 115 identities.")
        validate_table(first, second)
        changes, shifts = [], []
        for name, row in first.items():
            if row["status"] == "prediction_ready":
                truth = float(row["age"])
                original = float(row["expected_age"])
                estimate = float(second[name]["expected_age"])
                changes.append(abs(estimate - truth) - abs(original - truth))
                shifts.append(abs(estimate - original))
        if not changes:
            raise ValueError("No paired detections for a corruption condition.")
        results[condition] = {
            "matched_identities": len(changes),
            "candidate_minus_reference_mae_years": float(np.mean(changes)),
            "mean_absolute_candidate_reference_prediction_shift": float(np.mean(shifts)),
        }
    deltas = [row["candidate_minus_reference_mae_years"] for row in results.values()]
    passed = bool(
        np.mean(deltas) <= PROTOCOL["maximum_mean_corruption_mae_increase_years"]
        and max(deltas) <= PROTOCOL["maximum_single_corruption_mae_increase_years"]
    )
    return {"conditions": results, "mean_mae_change_years": float(np.mean(deltas)), "passed": passed}


def clean_criteria_pass(versus_reference: dict, versus_control: dict) -> bool:
    key = "identity_macro_gain_at_least_0p25_years_and_ci_below_zero"
    return bool(all(versus_reference["acceptance_checks"].values())
                and versus_control["acceptance_checks"][key])


@dataclass
class EpochSelection:
    """Strict improvement with epoch zero eligible and fixed patience."""

    best: float = float("inf")
    best_epoch: int = 0
    wait: int = 0

    def update(self, epoch: int, score: float) -> tuple[bool, bool]:
        if not np.isfinite(score):
            raise ValueError("Validation selection score must be finite.")
        improved = score < self.best
        if improved:
            self.best, self.best_epoch, self.wait = score, epoch, 0
        else:
            self.wait += 1
        stop = epoch > 0 and self.wait >= PROTOCOL["patience"]
        return improved, stop


class ExecutionBudget:
    """Count active execution across commands, excluding user idle time."""

    def __init__(self, root: Path):
        self.path = root / "execution_budget.json"
        self.lock = root / "active_stage.lock"
        self.started = time.monotonic()
        self.previous = 0.0
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("active"):
                raise RuntimeError("Previous stage was interrupted. Inspect artifacts before restarting.")
            self.previous = float(data["elapsed_seconds"])

    def check(self) -> None:
        elapsed = self.previous + time.monotonic() - self.started
        if elapsed >= PROTOCOL["budget_seconds"]:
            raise TimeoutError("The predeclared 90-minute execution budget has been reached.")

    def __enter__(self):
        self.check()
        descriptor = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(descriptor)
        write_json(self.path, {"active": True, "elapsed_seconds": self.previous})
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        write_json(self.path, {
            "active": False,
            "elapsed_seconds": self.previous + time.monotonic() - self.started,
            "last_stage_error": str(exc_value) if exc_value else None,
            "process_memory_at_stage_end": process_memory(),
        })
        self.lock.unlink()
