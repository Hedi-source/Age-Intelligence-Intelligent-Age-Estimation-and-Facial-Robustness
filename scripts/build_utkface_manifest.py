"""Command-line entry point for the age-only UTKFace preparation utility."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from age_intelligence.data.utkface import build_utkface_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a local age-only UTKFace manifest and quarantine conflicting exact duplicates."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "work" / "utkface")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_utkface_manifest(args.dataset_root, args.output_dir, args.workers)
    print(json.dumps(summary, indent=2))
    print(f"Local outputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
