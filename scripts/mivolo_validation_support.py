"""Frozen comparison rules and inference adapter; no data access at import."""
from __future__ import annotations
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_mivolo_pilot import EXPECTED_V2_SHA256, digest

PROTOCOL = {
    "version": "mivolo-validation-v1", "images": 3406, "identities": 115,
    "primary": "paired_identity_macro_point_age_mae", "minimum_gain": .25,
    "maximum_image_mae_increase": .25, "maximum_supported_band_increase": 1.,
    "band_minimum_images": 50, "band_minimum_identities": 30,
    "bootstrap_replicates": 5000, "bootstrap_seed": 2026,
    "all_prediction_statuses_must_match_reference": True,
    "seconds_budget": 7200, "rss_budget_gib": 6,
    "age_clipping": False, "body": "official_normalized_black", "threads": 4,
    "crop_margin": 0., "detector_threshold": .6,
    "comparison_is_independent": False,
}
STUDY_SHA = "68f87a63d375b12a70e9a6b7648328d4cba820b6d3ed45dacd06f2bdb88c1bf9"
REFERENCE_SHA = "8d61a9a99fc35480f3ad688b2b5d5fe79b9652cd0afabd59ce29d0d2c18f9dfd"


def band(age):
    if not np.isfinite(age):
        raise ValueError("Age must be finite.")
    return "0-12" if age < 13 else "13-19" if age < 20 else "20-39" if age < 40 else "40-59" if age < 60 else "60+"


def validate_rows(rows, images=3406, identities=115):
    if len(rows) != images or len({r["subject_id"] for r in rows}) != identities:
        raise ValueError("Unexpected image/identity count.")
    if len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("Duplicate filename.")
    for row in rows:
        p = Path(row["filename"])
        if p.is_absolute() or ".." in p.parts or not row["subject_id"]:
            raise ValueError("Unsafe path or identity.")
        if not np.isfinite(float(row["age"])) or not 0 <= float(row["age"]) <= 120:
            raise ValueError("Invalid age label.")


def compare(reference, candidate, required_identities=115):
    if len(reference) != len(candidate):
        raise ValueError("Lost prediction records.")
    ids, bands, pairs = defaultdict(list), defaultdict(list), []
    for a, b in zip(reference, candidate):
        if any(a[k] != b[k] for k in ("filename", "subject_id")) or float(a["age"]) != float(b["age"]):
            raise ValueError("Prediction ordering, identity or label mismatch.")
        if b["status"] == "prediction_ready" and not np.isfinite(float(b["point_age"])):
            raise ValueError("Successful predictions must be finite.")
        if a["status"] == b["status"] == "prediction_ready":
            age = float(a["age"])
            errors = (abs(float(a["expected_age"])-age), abs(float(b["point_age"])-age))
            ids[a["subject_id"]].append(errors)
            bands[band(age)].append((a["subject_id"], errors))
            pairs.append(errors)
    statuses_match = all(a["status"] == b["status"] for a, b in zip(reference, candidate))
    availability = {"reference": dict(Counter(a["status"] for a in reference)),
                    "candidate": dict(Counter(a["status"] for a in candidate)),
                    "status_mismatch_count": sum(a["status"] != b["status"] for a, b in zip(reference, candidate))}
    def success_rate(rows):
        return sum(r["status"] == "prediction_ready" for r in rows) / len(rows)
    availability.update(reference_success_rate=success_rate(reference), candidate_success_rate=success_rate(candidate))
    by_band_availability = {}
    for name in ("0-12", "13-19", "20-39", "40-59", "60+"):
        selected = [(a, b) for a, b in zip(reference, candidate) if band(float(a["age"])) == name]
        by_band_availability[name] = {"inputs": len(selected),
            "reference_successes": sum(a["status"] == "prediction_ready" for a, b in selected),
            "candidate_successes": sum(b["status"] == "prediction_ready" for a, b in selected)}
    base = {"availability": availability, "availability_by_age_band": by_band_availability,
            "paired_images": len(pairs), "paired_identities": len(ids),
            "independent_evaluation": False, "model_replacement_authorized": False}
    if not pairs:
        return {**base, "decision": "ineligible_no_paired_predictions", "acceptance_checks": {"paired_data": False}}
    identity_errors = np.asarray([np.mean(ids[s], axis=0) for s in sorted(ids)])
    delta = identity_errors[:, 1] - identity_errors[:, 0]
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    draws = rng.integers(0, len(ids), size=(PROTOCOL["bootstrap_replicates"], len(ids)))
    ci = np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()
    image_errors = np.mean(pairs, axis=0)
    band_metrics = {}
    for name, entries in bands.items():
        means = np.mean([e for _, e in entries], axis=0)
        n_ids = len({s for s, _ in entries})
        band_metrics[name] = {"images": len(entries), "identities": n_ids,
            "reference_mae": float(means[0]), "candidate_mae": float(means[1]),
            "difference_years": float(means[1]-means[0]),
            "guard_supported": len(entries) >= PROTOCOL["band_minimum_images"] and n_ids >= PROTOCOL["band_minimum_identities"]}
    checks = {
        "all_115_identities_paired": len(ids) == required_identities,
        "prediction_statuses_identical": statuses_match,
        "gain_at_least_0p25_and_ci_upper_below_zero": float(delta.mean()) <= -PROTOCOL["minimum_gain"] and ci[1] < 0,
        "image_mae_increase_at_most_0p25": float(image_errors[1]-image_errors[0]) <= PROTOCOL["maximum_image_mae_increase"],
        "supported_band_increase_at_most_one": all(m["difference_years"] <= PROTOCOL["maximum_supported_band_increase"] for m in band_metrics.values() if m["guard_supported"]),
    }
    return {**base, "reference_identity_macro_mae": float(identity_errors[:, 0].mean()),
            "candidate_identity_macro_mae": float(identity_errors[:, 1].mean()),
            "candidate_minus_reference_identity_macro_mae": float(delta.mean()),
            "paired_identity_bootstrap_95pct_ci": ci, "reference_image_mae": float(image_errors[0]),
            "candidate_image_mae": float(image_errors[1]), "mae_by_true_age_band": band_metrics,
            "acceptance_checks": checks,
            "decision": "passes_clean_gate_requires_review_and_robustness" if all(checks.values()) else "does_not_pass_clean_gate_keep_seed43"}


class MiVOLOAdapter:
    def __init__(self):
        import torch
        from safetensors.torch import load_file
        from run_mivolo_pilot import BASE, verify_downloads
        verify_downloads()
        torch.set_num_threads(4); torch.set_num_interop_threads(2)
        sys.path.insert(0, str(BASE / "upstream"))
        from mivolo.model.create_timm_model import create_model
        from mivolo.data.misc import prepare_classification_images
        path = BASE / "weights/v2/model.safetensors"
        if digest(path) != EXPECTED_V2_SHA256:
            raise ValueError("Wrong V2 weights.")
        self.config = json.loads((BASE / "weights/v2/config.json").read_text())
        if (self.config["model_name"], self.config["in_chans"], self.config["input_size"], self.config["min_age"], self.config["max_age"], self.config["avg_age"]) != ("mivolo_d1_384", 6, 384, 0, 122, 61.):
            raise ValueError("Unexpected V2 configuration.")
        state = load_file(str(path), device="cpu")
        if not all(k.startswith("mivolo.model.") for k in state):
            raise ValueError("Unexpected weight namespace.")
        self.model = create_model("mivolo_d1_384", pretrained=False, num_classes=3, in_chans=6)
        self.model.load_state_dict({k[len("mivolo.model."):]: v for k, v in state.items()}, strict=True)
        self.model.float().eval()
        self.torch, self.prepare = torch, prepare_classification_images
        self.body = self.prepare([None], 384)

    def predict(self, crop):
        import cv2
        pixels = self.prepare([cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)], 384)
        with self.torch.inference_mode():
            raw = self.model(self.torch.cat([pixels, self.body], dim=1))
        age = float(raw[0, 2])*122.+61.
        if not np.isfinite(age):
            raise ValueError("Nonfinite age.")
        return age
