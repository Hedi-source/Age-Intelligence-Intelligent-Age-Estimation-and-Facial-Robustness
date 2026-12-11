"""Run the calibrated local backend; no training, evaluation, or frontend build."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--origin", action="append", help="Allowed frontend origin; repeat for several.")
    args = parser.parse_args()
    import uvicorn
    from age_intelligence.backend.app import create_app
    from age_intelligence.backend.service import BackendSettings
    settings = BackendSettings(threads=args.threads,
                               allowed_origins=tuple(args.origin) if args.origin else BackendSettings.allowed_origins)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1,
                limit_concurrency=8, timeout_keep_alive=5)


if __name__ == "__main__":
    main()
