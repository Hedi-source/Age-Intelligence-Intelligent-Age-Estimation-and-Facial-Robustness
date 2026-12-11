"""Build local AgeDB manifests and a subject-disjoint validation/test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from age_intelligence.data.agedb import build_agedb_manifest_and_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create local AgeDB manifests and a fixed identity-disjoint validation/test split."
    )
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "work" / "agedb")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_agedb_manifest_and_split(
        images_root=args.images_root,
        output_dir=args.output_dir,
        workers=args.workers,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Local outputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
