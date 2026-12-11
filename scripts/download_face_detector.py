"""Download the pinned YuNet ONNX model into the Git-ignored artifacts folder."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/"
    "48b10fa505aeb51fbd127fc60a5c660040e823b7/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
EXPECTED_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
EXPECTED_SIZE = 232589
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(output_path: Path = DEFAULT_OUTPUT) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_file():
        if output_path.stat().st_size == EXPECTED_SIZE and sha256(output_path) == EXPECTED_SHA256:
            return output_path
        raise ValueError(f"Existing YuNet file failed pinned size/hash verification: {output_path}")

    request = Request(MODEL_URL, headers={"User-Agent": "AgeIntelligence/1.0"})
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent, prefix="yunet_", suffix=".download", delete=False
        ) as temporary:
            temp_path = Path(temporary.name)
            with urlopen(request, timeout=60) as response:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    temporary.write(block)
            temporary.flush()
            os.fsync(temporary.fileno())

        # Windows does not allow renaming or deleting a file while its handle
        # is open. Validate and atomically move it only after closing it.
        if temp_path.stat().st_size != EXPECTED_SIZE:
            raise ValueError(
                f"Unexpected YuNet file size: {temp_path.stat().st_size}; "
                f"expected {EXPECTED_SIZE}."
            )
        actual_sha = sha256(temp_path)
        if actual_sha != EXPECTED_SHA256:
            raise ValueError(f"YuNet SHA-256 mismatch: {actual_sha}")
        os.replace(temp_path, output_path)
    except Exception:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                # Preserve the original download/validation error. A stale
                # temporary file can be removed on the next run if locked.
                pass
        raise
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    path = download_model(args.output)
    print(f"Verified YuNet model: {path.resolve()}")
    print(f"SHA-256: {EXPECTED_SHA256}")
    print(f"Bytes: {EXPECTED_SIZE}")


if __name__ == "__main__":
    main()
