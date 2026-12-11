"""Serve the public MiVOLO Demo; no CORAL checkpoint or research run required."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    import uvicorn
    from age_intelligence.backend.public_mivolo_app import create_public_app
    from age_intelligence.backend.service import BackendSettings
    from age_intelligence.backend.public_mivolo_service import PublicMivoloInferenceService
    uvicorn.run(create_public_app(BackendSettings(), PublicMivoloInferenceService),
                host=args.host, port=args.port, workers=1,
                limit_concurrency=8, timeout_keep_alive=5)


if __name__ == '__main__':
    main()
