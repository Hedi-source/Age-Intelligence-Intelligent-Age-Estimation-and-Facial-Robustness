"""Run the current end-to-end detector and age model on one local image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "seed_comparison" / "coral_seed_43" / "best_model.keras",
    )
    parser.add_argument(
        "--detector-model",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx",
    )
    parser.add_argument("--crop-margin", type=float, default=0.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--calibration-dir", type=Path,
        default=PROJECT_ROOT / "artifacts/age_interval_calibration/coral_seed_43_full_image",
    )
    parser.add_argument("--deployment-manifest", type=Path, default=PROJECT_ROOT / "config/reference_deployment.json")
    parser.add_argument("--uncalibrated", action="store_true", help="Explicitly return raw intervals for research use.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from age_intelligence.inference.age_predictor import AgePredictor, AgePredictorConfig

    predictor = AgePredictor(
        AgePredictorConfig(
            model_path=args.model,
            detector_model_path=args.detector_model,
            crop_margin_ratio=args.crop_margin,
            threads=args.threads,
            calibration_directory=None if args.uncalibrated else args.calibration_dir,
            deployment_manifest=args.deployment_manifest,
        )
    )
    result = predictor.predict_file(args.image)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
