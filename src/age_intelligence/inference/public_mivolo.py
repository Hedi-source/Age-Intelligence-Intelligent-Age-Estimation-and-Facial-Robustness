"""Public serving binding; historical research bindings remain unchanged.

This verifies a separate, complete runtime inventory. The calibration lock is
authenticated as provenance, not recursively executed as a research dependency.
It is never rewritten. Prediction/interval methods are inherited unchanged.
"""
import importlib.metadata
import json
from pathlib import Path
import sys

from age_intelligence.inference.mivolo_predictor import (
    MivoloPredictor, sha, validate_calibrator, MODEL_SHA, DETECTOR_SHA,
    CALIBRATOR_SHAS, LOCK_SHA,
)
from age_intelligence.inference.face_detection import YuNetFaceDetector

ROOT = Path(__file__).resolve().parents[3]
CALIBRATION = 'artifacts/mivolo_absolute_calibration_v1/'
PACKAGES = {'torch': '2.5.1+cpu', 'torchvision': '0.20.1+cpu',
            'timm': '0.8.13.dev0', 'numpy': '1.26.4', 'Pillow': '10.4.0',
            'opencv-python-headless': '4.10.0.84', 'safetensors': '0.4.5'}
ARTIFACT_FILES = (
    'artifacts/mivolo_pilot/weights/v2/model.safetensors',
    'artifacts/models/face_detection_yunet_2023mar.onnx',
    CALIBRATION + 'protocol_lock.json',
    CALIBRATION + 'calibrator_80.json', CALIBRATION + 'calibrator_90.json',
    'artifacts/mivolo_pilot/downloads.json',
    *('artifacts/mivolo_pilot/upstream/' + p for p in (
        'LICENSE', 'README.md', 'mivolo/__init__.py', 'mivolo/data/__init__.py',
        'mivolo/data/misc.py', 'mivolo/model/__init__.py',
        'mivolo/model/create_timm_model.py', 'mivolo/model/cross_bottleneck_attn.py',
        'mivolo/model/mivolo_model.py')),
    *('artifacts/mivolo_pilot/weights/v2/' + p for p in (
        'README.md', 'config.json', 'configuration_mivolo.py',
        'mivolo_image_processor.py', 'modeling_mivolo.py')),
)
SOURCE_FILES = (
    'src/age_intelligence/__init__.py',
    'src/age_intelligence/inference/__init__.py',
    'src/age_intelligence/backend/__init__.py',
    'src/age_intelligence/evaluation/__init__.py',
    'src/age_intelligence/inference/public_mivolo.py',
    'src/age_intelligence/inference/mivolo_predictor.py',
    'src/age_intelligence/inference/face_detection.py',
    'src/age_intelligence/inference/age_predictor.py',
    'src/age_intelligence/inference/calibration_binding.py',
    'src/age_intelligence/evaluation/interval_calibration.py',
    'src/age_intelligence/backend/public_mivolo_service.py',
    'src/age_intelligence/backend/public_mivolo_app.py',
    'src/age_intelligence/backend/mivolo_service.py',
    'src/age_intelligence/backend/service.py', 'src/age_intelligence/backend/app.py',
    'scripts/serve_backend.py', 'scripts/serve_public_mivolo_backend.py',
    'scripts/mivolo_absolute_calibration_support.py',
    'scripts/mivolo_validation_support.py', 'scripts/run_mivolo_pilot.py',
    'scripts/prepare_mivolo_pilot.py',
)


def load_public_binding(root=None):
    root = Path(root or ROOT).resolve()
    deployment = json.loads((root / 'config/mivolo_public_deployment.json').read_text())
    if (deployment.get('contract_id') != 'mivolo-public-runtime-v1' or
            deployment.get('packages') != PACKAGES or
            set(deployment.get('artifact_hashes', {})) != set(ARTIFACT_FILES + SOURCE_FILES)):
        raise ValueError('Public MiVOLO runtime contract differs')
    for relative, expected in deployment['artifact_hashes'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError('Public MiVOLO required artifact/source hash mismatch: ' + relative)
    for package, version in PACKAGES.items():
        if importlib.metadata.version(package) != version:
            raise ValueError('Validated inference package version differs')
    sys.path.insert(0, str(root / 'scripts'))
    from mivolo_absolute_calibration_support import PIPELINE
    if deployment['pipeline'] != PIPELINE:
        raise ValueError('Public runtime pipeline differs')
    fixed = {ARTIFACT_FILES[0]: MODEL_SHA, ARTIFACT_FILES[1]: DETECTOR_SHA,
             CALIBRATION + 'protocol_lock.json': LOCK_SHA,
             **{CALIBRATION + f'calibrator_{k}.json': v for k, v in CALIBRATOR_SHAS.items()}}
    if any(deployment['artifact_hashes'][p] != h for p, h in fixed.items()):
        raise ValueError('Unapproved public model/calibrator pins')
    calibrators = {}
    for level in CALIBRATOR_SHAS:
        c = json.loads((root / CALIBRATION / f'calibrator_{level}.json').read_text())
        validate_calibrator(c, level, PIPELINE)
        calibrators[level] = c
    return deployment, calibrators


class PublicMivoloPredictor(MivoloPredictor):
    def __init__(self, adapter=None, detector=None):
        self.deployment, self.calibrators = load_public_binding()
        sys.path.insert(0, str(ROOT / 'scripts'))
        from mivolo_validation_support import MiVOLOAdapter
        self.adapter = adapter if adapter is not None else MiVOLOAdapter()
        self.detector = detector if detector is not None else YuNetFaceDetector(
            ROOT / ARTIFACT_FILES[1], score_threshold=.6)
        if (self.detector.score_threshold, self.detector.nms_threshold,
                self.detector.top_k, self.detector.MAX_DETECTION_SIDE) != (.6, .3, 5000, 1280):
            raise ValueError('Runtime detector differs from calibration')
