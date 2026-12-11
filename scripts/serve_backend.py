"""Start the Demo with MiVOLO by default, or select the preserved CORAL backup.

Each model runs in its existing, separate Python environment. No training,
calibration or evaluation is performed by this launcher.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def launch_command(model: str, arguments: list[str]) -> list[str]:
    if model == "mivolo":
        interpreter = ROOT / "artifacts/mivolo_pilot/environment/Scripts/python.exe"
        script = ROOT / "scripts/serve_public_mivolo_backend.py"
    elif model == "coral":
        interpreter = ROOT / ".venv/Scripts/python.exe"
        script = ROOT / "scripts/serve_coral_backend.py"
    else:
        raise ValueError("Unknown Demo model")
    if not interpreter.is_file() or not script.is_file():
        raise FileNotFoundError(f"Required {model} environment or launcher is missing")
    return [str(interpreter), str(script), *arguments]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mivolo", "coral"), default="mivolo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args, remaining = parser.parse_known_args()
    arguments = ["--host", args.host, "--port", str(args.port), *remaining]
    command = launch_command(args.model, arguments)
    print(f"AgeLens Demo: {args.model} ({command[0]})", flush=True)
    # Never silently fall back to another engine if the selected service fails.
    try:
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
